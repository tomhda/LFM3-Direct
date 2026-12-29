# How LFM3-Direct works

[Usage](../README.md) · [日本語](ja/how-it-works.md)

## Division of work

LFM3-1.7B has 24 layers: 13 with a short convolution (kernel size 7) and 11 with attention.

| Device | Work |
|---|---|
| NPU | All matrix products and SiLU gates of the 24 layers, and a 2-bit output layer |
| NPU, decode and prefill with up to 64 tokens | RMSNorm, residual additions and short convolutions |
| NPU, prefill with more than 64 tokens | Attention |
| CPU (AVX-512) | Embedding lookup, the KV cache, and the recomputation of the largest logits |
| CPU, decode and prefill with up to 64 tokens | Attention with RoPE |
| CPU, prefill with more than 64 tokens | RMSNorm, residual additions, short convolutions and RoPE |

In decode and in prefill with up to 64 tokens, one NPU run covers everything from the output of one attention layer to the input of the next. A forward pass takes 12 runs, for two consecutive tokens in decode or for 32 tokens in prefill. Prefill with more than 64 tokens takes 3 runs per layer for 128 or 256 tokens.

## Files

| Path | Contents |
|---|---|
| [`npu/lfm3.cc`](../npu/lfm3.cc) | AIE2P kernels for decode |
| [`npu/prompt.cc`](../npu/prompt.cc) | AIE2P kernels for prefill with up to 64 tokens |
| [`npu/prefill.cc`](../npu/prefill.cc) | AIE2P kernels for prefill with more than 64 tokens |
| [`npu/product.py`](../npu/product.py), [`npu/prefill_product.py`](../npu/prefill_product.py), [`npu/prefill_chain.py`](../npu/prefill_chain.py) | Generate the assembly of the prefill matrix products from modulo schedules |
| [`npu/simd.h`](../npu/simd.h), [`npu/pair.h`](../npu/pair.h), [`npu/layout.h`](../npu/layout.h) | Operations and data layouts shared by the kernels and the host |
| [`npu/graph.py`](../npu/graph.py), [`npu/prompt_graph.py`](../npu/prompt_graph.py), [`npu/prefill_graph.py`](../npu/prefill_graph.py) | Core placement, data movement and instruction streams (mlir-aie) |
| [`engine/engine.cpp`](../engine/engine.cpp) | GGUF loader, weight layout, XRT runs, attention |
| [`engine/prefill.h`](../engine/prefill.h) | Host side of the prefill with more than 64 tokens |
| [`engine/draft.h`](../engine/draft.h) | Host side of the draft model |
| [`engine/check.h`](../engine/check.h) | Checks of the NPU results |
| [`engine/lfm3.py`](../engine/lfm3.py) | Python binding |

## Decode

Decode uses 32 cores: two sets of 16 cores compute one token each, for two consecutive tokens.

- Each of the two MM2S channels of a shim tile sends weights to the two cores with the same rows, one in each set. The 16 cores of a set divide the rows of every matrix in units of 32. Each weight stream starts at a multiple of 512 KB.
- The weight stream also carries descriptions of the next operations, normalization weights and convolution states. A single xclbin therefore runs every layer.
- In each set, four neighboring cores collect their results through shared memory. One memory tile joins the four groups and broadcasts them to all cores of the set and to the host. Every core keeps the complete residual stream and builds the input of the next product itself.
- The short convolution of the second token needs the new state of the first one. The two cores with the same rows are vertical neighbors and pass this state through shared memory.
- Four instruction streams (first, middle, last, and last without the output layer) set the length of the transfers.
- The host writes a mark at the end of the result buffer and continues as soon as the NPU has overwritten it. It collects the completion signal of the driver after it has started the next run.

### Two tokens at once

The weight transfers determine the decode time, so a forward pass with two tokens takes little longer than with one (see Performance). `Engine.step()` computes a prediction of the next token as the second one. If the next call has this token, it returns the logits from the finished results. Otherwise the next token overwrites the KV cache entries and the convolution states of the second one.

The prediction looks for the last 3 tokens, then for the last 2 and the last one, in the tokens seen so far, and takes the token that followed the most recent match. The search covers the prompt, the generated tokens and earlier contexts. If recent predictions were right too rarely to save time, the engine computes a single token.

The logits are bitwise identical to those of single tokens. [`check_two.py`](../check_two.py) verifies this.

### Repeated text

`Engine.follow()` verifies up to 31 predicted tokens in one forward pass. `chat.py` uses it for answers that repeat parts of the context, such as a corrected text or program: `Copies` looks for the last 4 or more tokens in the context and predicts the tokens that followed them.

- The forward pass uses the prefill program for 32 tokens, which also returns the residual after the last layer.
- The output layer for these tokens is quantized to 4 bits and takes 3 more runs of the same program. The CPU recomputes the largest logits with the Q6_K weights. The weights for these runs take 216 MB.
- The CPU draws a token at every position with repetition penalty, top-k and temperature, from the logits after the preceding tokens. The predictions are accepted up to the first one that differs from the drawn token. The KV cache and the convolution states continue from the last accepted token.
- The number of predictions depends on how many were right recently. If they are not expected to save time, `chat.py` uses `Engine.step()`.

### Draft model

With `--draft`, `chat.py` uses speculative decoding with [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2), a draft model with 5 layers that predicts a block of 15 tokens in one forward pass. Its inputs are the residuals after layers 2, 6, 10, 18 and 22 of LFM3-1.7B, counted from 0.

- The matrix products, convolutions, feed-forward blocks and RMSNorm of the draft model run on the NPU, in the same xclbin as the forward pass of `Engine.follow()`. The attention runs on the CPU.
- `Engine.guesses()` arranges the 15 most probable predictions as a tree. `Engine.follow()` verifies all branches in one forward pass and accepts the longest one that matches the drawn tokens.
- Prefill with up to 64 tokens and `Engine.follow()` extract the residuals on the NPU. Prefill with more than 64 tokens takes them from the CPU, which holds the residual stream there.
- `chat.py` uses the predictions from repeated text instead when they have recently been right more often.

The accepted tokens do not depend on the predictions: they are the ones that `Engine.follow()` returns without predictions. [`check_draft.py`](../check_draft.py) verifies this.

### Output layer

The NPU computes the logits of the whole vocabulary with an output layer quantized to 2 bits. The CPU then recomputes at least the 512 largest ones with the Q6_K weights of the GGUF file and a float32 input. If the 50th largest recomputed value minus 4 times the error (root mean square) is below the smallest candidate, the CPU also recomputes the logits down to that value. The other logits remain approximations from the 2-bit weights. The logits of control tokens such as `<|im_end|>` are always recomputed.

The output layer takes 74 MB of transfers per forward pass, a quarter of what one byte per value would take.

## Prefill

The number of tokens before the end of the prompt selects one of two programs, each with its own xclbin and 32 cores.

The tokens at the end run in a forward pass that returns the logits. With up to 65 new tokens, this is the decode path with the last token. With 66 or more, it is the forward pass of `Engine.follow()` with the last 32 tokens: prefill with more than 64 tokens rounds the inputs of matrix products more, and errors at the end of the prompt affect the logits most.

The table compares this with running only the last token through the decode path. The accuracy columns compare the logits of the choices A to D in 302 JMMLU questions with a float32 computation of the same weights. The error is computed after subtracting the mean of the four logits.

| End of the prompt | Error of the logits of A to D (mean RMS) | Choice differs from float32 | Prefill time before v0.3.0 (512 / 1,024 / 3,500 tokens) |
|---|---:|---:|---:|
| Last token through the decode path | 0.083 | 7 / 302 | 83 / 134 / 456 ms |
| Last 32 tokens in the forward pass of `Engine.follow()` | 0.033 | 3 / 302 | 93 / 149 / 479 ms |

### More than 64 tokens

The program processes chunks of 128 tokens. A layer takes three runs:

1. The input projection of the short convolution, or the projections to queries, keys, values and gates
2. The output projection of the short convolution, or the attention with its output projection
3. The feed-forward block

- Two vertically adjacent cores form a pair, share a weight stream and compute 64 tokens each. Each core expands the 4-bit weights of 32 rows to bfp16 values that include the scales. The other core reads them through shared memory.
- The two pairs of a column receive the same weight stream. In a run with two chunks, each pair computes one of them with the same weights. In a run with one chunk, each pair uses its half of the stream.
- The matrix products of 256 columns, 16 in total, form a single modulo-scheduled instruction sequence without idle cycles between them. Memory tiles keep the inputs and send them again for every group of rows.
- Each pair computes the attention of one query head. It reads the keys and values from host memory in blocks of 32 positions. The host writes the number of blocks into the instruction stream before each run. Layers with a sliding window start at the first block of the window.
- Between two runs, the CPU computes RMSNorm, the residual additions, the short convolutions, RoPE and the sigmoid of the attention gates, and converts the next inputs to bfp16.
- Up to 4 runs at different steps are in progress. The CPU prepares the next step of one while the NPU computes another. With more than 256 tokens, a run contains up to two chunks.
- The last layer, a short convolution, only has to leave the states after the last 6 tokens. Runs that do not contain these tokens end with the keys and values of layer 22, or with its output if the draft model needs it. The results do not change.
- The weights for this program take 809 MB in addition to those of the other programs.

### Up to 64 tokens

Two vertically adjacent cores form a pair, and each weight transfer serves 32 tokens.

- The weights arrive in the memory of the lower core. Both cores read them from there through shared memory, and each computes 16 tokens.
- A core keeps only its own rows of the residual stream and the current input of the product.
- After every 512 columns, two stages of memory tiles join the inputs from the 16 pairs and broadcast them to the 16 cores that work on the same tokens.
- Weights are stored in blocks of 32 rows × 256 columns (4,608 bytes) with 4-bit values and bfloat16 scales. The load instructions of the core expand the values to 8 bits. This layout takes 816 MB in addition to the decode weights.
- Two batches of 32 tokens are processed concurrently, one NPU run apart. While the NPU computes one batch, the CPU computes the attention of the other. The results are bit-identical to processing one batch at a time.

## Context reuse

`Engine.read()` compares its argument with the tokens in the context and processes only the tokens after the common prefix. If the context continues differently, the engine returns to the end of the previous `read()`.

The KV cache needs no copy for this, because entries before the restored position stay valid. A short convolution depends on the previous 6 tokens. `read()` therefore saves the convolution states of the 13 layers (0.7 MB) and writes them back when it returns.

The chat template of LFM3 removes the reasoning from earlier answers. With reasoning enabled, the engine processes the previous answer again without it.

## Error detection

After a failed memory access, the NPU can return wrong results while XRT reports success. The engine therefore verifies the results during inference with Freivalds' algorithm: for a matrix product y = W x, it compares a sum of the elements of y with random signs with the product of x and the same sum of the rows of W, which is computed when the model is loaded. One dot product on the CPU verifies all rows of a group.

| Results | Verified part | Largest error in normal operation | Limit |
|---|---|---:|---:|
| Prefill with more than 64 tokens: projections and the output of the feed-forward block | Last 128 tokens: all 16 groups of rows for 4 tokens. Other chunks: one group for one token | 0.060 | 0.15 |
| Prefill with more than 64 tokens: gated values of the feed-forward block | 240 of 7,680 channels, computed on the CPU | 0.081 | 0.2 |
| Prefill with more than 64 tokens: attention | The heads of one key and value head for one token, computed on the CPU | 0.098 | 0.25 |
| Prefill with up to 64 tokens: input projection of the attention layers | All rows for one token | 0.0001 | 0.005 |
| Decode: input projection of the attention layers | All rows | 0.008 | 0.03 |
| Output layer | All rows | 0.011 | 0.04 |
| Output layer of `Engine.follow()` | All rows for one token | 0.006 | 0.02 |

Errors are relative to the typical size of the sum. The largest values come from 8,096 prompts of JMMLU, GSM8K and other questions.

If an error exceeds its limit or a run fails, `Engine` opens the NPU again, processes the tokens in the context again and repeats the call, up to twice. `Engine.recovered` counts these recoveries.

In a test that shifted the weights of one pair of cores, the first forward pass detected all 100 cases. After recovery, the next 24 tokens were identical to those without the error in all 8 cases. A recovery took 2.3 s, or 14 s after a timeout of the NPU. The verification adds 6% to the prefill time with 512 tokens and at most 2% with 128, 1,024 and 3,500 tokens. In decode and in prefill with up to 64 tokens, the verified projection is the last matrix product of each NPU run; the other products of the run are not verified. In longer prompts, an error that affects a single pair and only tokens before the last 128 can remain undetected.

## Numerics

- The engine reads the Q4_0 weights of the GGUF file without requantization. Their scales are exactly representable in bfloat16.
- The output layer for the NPU is quantized from Q6_K to four levels (−1.5, −0.5, 0.5, 1.5) times a scale for every 64 values, which is their root mean square. The recomputation on the CPU uses the Q6_K values unchanged.
- Decode converts a 4-bit weight `q` to the bfloat16 value `128 + q` by combining it with `0x4300`. A correction from the sum of the inputs removes the offset.
- Decode rounds the inputs of matrix products to bfloat16. Prefill with up to 64 tokens represents them as the sum of two bfp16 values, which share an exponent among 8 values and have 8-bit mantissas. Prefill with more than 64 tokens uses one bfp16 value, and the core rounds the products of the 4-bit weights and their scales to bfp16. All of them accumulate in float32.
- The attention on the NPU uses bfp16 for queries, keys, values and attention weights. In the values, 8 consecutive positions share an exponent. The exponential function and the sigmoid of the feed-forward gates use bfloat16 instructions of the core.
- Products of two float32 values are split into high and low bfloat16 parts.

When it loads a model, the engine compares every stage of the first NPU run and the output layer with a float32 computation on the CPU. It stops with an error if the relative L2 error reaches 0.01. It also runs both prefill programs with the same 96 tokens and compares the values of the last attention layer, with a limit of 0.1.

## Accuracy

[`check_model.py`](../check_model.py) compares the logits with the LFM3 layers of transformers, computed in float32 with the weights of the same GGUF file. It uses four prompts of 19 to 442 tokens with 232 tokens generated greedily after them, and a context of 4,000 tokens with 40 generated tokens.

| Processing | Positions | Same argmax | Relative L2 error of the 50 largest logits | Relative L2 error of all logits |
|---|---|---:|---:|---:|
| Decode only | 232 generated tokens | 232 / 232 | | |
| Decode only | All 744 positions | 734 / 744 | | 0.21–0.24 (every 8th position) |
| `Engine.follow()` | 232 generated tokens, passed as predictions | 232 / 232 | | |
| Prefill, then decode | 195 positions from the end of the prompts with 19–30 tokens | 195 / 195 | 0.0010 | 0.23 |
| Prefill, then decode | 41 positions from the end of the prompt with 442 tokens | 41 / 41 | 0.0049 | 0.21 |
| Prefill, 100 tokens at a time | Every 100th position up to 4,000, and 40 generated tokens | 78 / 80 | 0.0058 | 0.16 |

Errors are medians per prompt. Most of the error of all logits comes from the approximation of the logits that are not recomputed. It uses 2-bit weights of the output layer, and 4-bit weights in `Engine.follow()` and at the end of a prefill with 66 tokens or more.

Prefill with more than 64 tokens is less accurate than with up to 64 tokens, because the inputs of its matrix products have 8-bit mantissas. At the two positions with a different argmax, the reference logits of the two tokens differ by 0.75 and 0.45. The largest error of the 50 largest logits is 0.010 with the 442-token prompt and 0.13 in the context of 4,000 tokens.

The prefill test first processes other tokens and returns to a saved state, which covers context reuse. All 10 differences with decode only are in the 442-token prompt. In that prompt, rounding only the inputs of matrix products to bfloat16 in transformers changes the argmax at 7 positions, with a median relative L2 error of 0.0039.

### Benchmarks

The table compares the number of correct answers with the original model without quantization: the BF16 weights of LFM3-1.7B, computed by transformers in float32. Greedy decoding, no repetition penalty, reasoning disabled.

| Benchmark | Questions | Original model | LFM3-Direct | Difference (95% confidence interval) |
|---|---:|---:|---:|---:|
| JMMLU | 1,508 | 537 (35.6%) | 559 (37.1%) | +1.5 points (−0.4 to +3.3) |
| GSM8K | 150 | 116 (77.3%) | 115 (76.7%) | −0.7 points (−6.4 to +5.1) |

- **JMMLU**: every fifth of the 7,536 test questions, without examples. The answer is the choice from A to D with the largest logit. On all 7,536 questions, LFM3-Direct answers 2,904 correctly (38.5%).
- **GSM8K**: the first 150 test questions. The last number of an answer of up to 512 tokens is graded.

Neither difference is statistically significant. The lower end of the interval for JMMLU is −0.4 points. The interval for GSM8K is wide because of the small number of questions.

**With DFlash2.** `Engine.follow()` computes the tokens of the answer instead of `Engine.step()`. The predictions do not affect which tokens are drawn. The two programs round differently, so the answers can differ.

| Benchmark | Answers | Without DFlash2 | With DFlash2 | Difference (95% confidence interval) |
|---|---:|---:|---:|---:|
| JMMLU | 1,508 | 559 (37.1%) | 559 (37.1%) | 0 |
| GSM8K | 150 | 115 (76.7%) | 114 (76.0%) | −0.7 points (−3.6 to +2.3) |
| GSM8K, reasoning enabled | 300 | 283 (94.3%) | 275 (91.7%) | −2.7 points (−5.7 to +0.4) |

- **JMMLU** only uses the logits after the prompt, which are the same.
- **GSM8K with reasoning** uses the default sampling settings of `chat.py`, two random seeds for each of the 150 questions and up to 3,000 tokens per answer. The reasoning did not end within this limit in 6 answers without and 13 answers with DFlash2. They count as wrong.

The differences are not statistically significant. At 10,306 positions of answers with reasoning, the average total variation distance between the sampling probabilities and those of a float32 computation with the same weights is 0.0022 for `Engine.step()` and 0.0015 for `Engine.follow()`.

## Performance

Measured on a Ryzen AI 7 PRO 350 with 32 GB of memory, Windows 11 and NPU driver 32.0.20102.4480. The NPU power mode is Performance unless a table states Default.

### Comparison

Medians of 4 runs with the ranges in parentheses. All engines had the same prompts, greedy decoding, 128 generated tokens, reasoning disabled and a context length of 4,096. Each run started a new process and processed a short prompt first. FastFlowLM and llama.cpp ran one after another in rotated order. LFM3-Direct ran on another day, each time after the CPU had cooled to 60 °C or less.

**Prefill (s)**

| Prompt tokens | LFM3-Direct v0.2.0 (NPU) | FastFlowLM (NPU) | llama.cpp (CPU) | llama.cpp (GPU) |
|---:|---:|---:|---:|---:|
| 64 | 0.046 (0.044–0.047) | 0.494 (0.472–0.522) | 0.269 (0.241–0.296) | 0.172 (0.166–0.201) |
| 128 | 0.057 (0.054–0.058) | 0.459 (0.451–0.464) | 0.517 (0.434–0.579) | 0.192 (0.189–0.209) |
| 256 | 0.067 (0.067–0.068) | 0.458 (0.450–0.462) | 0.971 (0.783–1.059) | 0.366 (0.334–0.404) |
| 512 | 0.092 (0.090–0.094) | 0.580 (0.572–0.587) | 1.919 (1.778–2.004) | 0.592 (0.532–0.598) |
| 1,024 | 0.143 (0.141–0.146) | 0.800 (0.788–0.804) | 3.880 (3.239–4.061) | 1.171 (1.125–1.411) |
| 2,048 | 0.266 (0.262–0.288) | 1.261 (1.232–1.273) | 7.906 (6.883–8.207) | 1.984 (1.825–2.001) |
| 3,500 | 0.461 (0.457–0.467) | 2.328 (2.325–2.355) |  |  |

**Decode (tok/s)**

| Prompt tokens | LFM3-Direct v0.2.0 (NPU) | FastFlowLM (NPU) | llama.cpp (CPU) | llama.cpp (GPU) |
|---:|---:|---:|---:|---:|
| 64 | 79.7 (77.9–80.8) | 42.6 (41.5–43.6) | 37.5 (35.9–48.5) | 56.5 (51.6–60.3) |
| 128 | 89.6 (87.8–90.6) | 43.0 (42.1–44.3) | 36.8 (35.3–46.2) | 48.1 (46.6–50.2) |
| 256 | 90.9 (89.6–91.6) | 42.6 (41.6–43.9) | 35.8 (35.2–44.5) | 59.9 (52.7–60.6) |
| 512 | 82.1 (81.6–82.3) | 42.4 (41.3–43.8) | 35.7 (34.7–41.6) | 55.1 (49.9–62.6) |
| 1,024 | 82.3 (81.6–82.7) | 41.9 (40.7–42.7) | 34.6 (34.3–41.1) | 52.4 (49.3–55.9) |
| 2,048 | 78.5 (78.4–79.1) | 40.6 (38.9–41.5) | 33.5 (33.0–38.0) | 49.1 (44.4–51.7) |
| 3,500 | 69.0 (68.6–69.1) | 39.5 (39.2–41.0) |  |  |

**CPU load (cores)**

| Prompt tokens | LFM3-Direct v0.2.0 (NPU) | FastFlowLM (NPU) | llama.cpp (CPU) | llama.cpp (GPU) |
|---:|---:|---:|---:|---:|
| 64 | 0.5 | 0.9 | 4.5 | 0.5 |
| 128 | 0.5 | 0.2 | 4.7 | 0.5 |
| 256 | 0.6 | 0.2 | 5.0 | 1.1 |
| 512 | 0.6 | 0.2 | 5.5 | 0.9 |
| 1,024 | 0.7 | 0.3 | 6.1 | 1.2 |
| 2,048 | 0.9 | 0.4 | 6.7 | 1.2 |
| 3,500 | 1.1 | 0.3 |  |  |

- **CPU load** is the CPU time of the process during prefill and decode, divided by the elapsed time.
- **FastFlowLM** 1.0.17 ran `lfm3:1.7b` through `flm serve` with `--prefix-slots 0`. The values are `prefill_duration_ttft` and `decoding_speed_tps` from the API response. It processes prompts below 128 tokens on the CPU.
- **llama.cpp** b13721 ran the same GGUF file through `llama-server` with `cache_prompt` disabled. The values are `timings` from the API response. The CPU run used 4 threads for decode and 8 for prefill, the fastest of three settings. The GPU run used the Vulkan backend on the integrated Radeon 860M with all layers offloaded.
- **LFM3-Direct** values are the time of `Engine.read()` and the rate of `Engine.step()`. They include correct predictions of the next token: 128 tokens took 101–120 forward passes.
- Windows execution speed throttling was disabled for all processes. The Windows power plan was Balanced on AC power.

### Decode by context length

Time of one forward pass in ms. Averages of 40 passes at each position, measured twice, with a version before v0.2.0.

| Position | One token | Two tokens | NPU | Attention (one token) | Attention (two tokens) |
|---:|---:|---:|---:|---:|---:|
| 128 | 13.9–14.1 | 14.4–14.9 | 12.8–13.1 | 0.3 | 0.5–0.7 |
| 512 | 13.4–13.7 | 14.7–14.9 | 12.2–12.7 | 0.6 | 1.1 |
| 1,024 | 13.6–13.8 | 15.3 | 12.1–12.8 | 0.9 | 1.5–1.6 |
| 2,048 | 14.2–14.6 | 16.0–16.3 | 12.2–12.8 | 1.4 | 2.2–2.4 |
| 3,500 | 15.0–15.2 | 18.0 | 12.2–13.1 | 2.1 | 3.7 |

### Decode by kind of answer

Speed in tok/s when 12 answers of the model (88–400 tokens) are passed to `Engine.step()`. Two runs.

| Answer | v0.1.0 | This version | Tokens per forward pass |
|---|---:|---:|---:|
| Explanations in Japanese | 57.3–60.5 | 81.5–81.7 | 1.12 |
| Explanations in English | 60.1 | 82.4–82.7 | 1.12 |
| Code | 60.1–60.3 | 82.4–82.7 | 1.13 |
| Corrections of a given text or program | 60.3–60.7 | 121.6–123.1 | 1.72 |

The CPU load of this version is 0.5–0.6 cores.

Speed of `chat.py` in tok/s for 17 questions with temperature 0.1 and reasoning disabled. Two runs, NPU power mode Default. A forward pass of `Engine.follow()` takes longer than one of `Engine.step()`.

| Answer | Questions | `Engine.step()` only | With `Engine.follow()` | Tokens per forward pass |
|---|---:|---:|---:|---:|
| Explanations in Japanese | 3 | 76–82 | 74–82 | 1.14 |
| Explanations in English | 3 | 75–79 | 73–77 | 1.08 |
| Code | 3 | 79–84 | 75–80 | 1.12 |
| Corrections, prompts of 112–180 tokens | 3 | 100–127 | 132–328 | 2.80 |
| Corrections, prompts of 416–986 tokens | 3 | 110–117 | 150–676 | 5.59 |
| Summaries, prompts of 1,028 and 3,026 tokens | 2 | 78–81 | 77–82 | 1.31–1.40 |

The CPU load with `Engine.follow()` is 0.5–0.6 cores for explanations and code and 0.5–1.5 cores for corrections.

### Speculative decoding

Speed of `chat.py` in tok/s for 42 questions with the default sampling settings and up to 400 tokens per answer. One run. The values are all tokens of a kind divided by their total time, with the range of the single answers in parentheses.

| Answer | Questions | Without DFlash2 | With DFlash2 | Tokens per forward pass with DFlash2 |
|---|---:|---:|---:|---:|
| Explanations in Japanese | 8 | 80 (78–82) | 99 (81–116) | 2.60 |
| Explanations in English | 4 | 79 (75–82) | 137 (126–174) | 3.59 |
| Code | 4 | 81 (78–84) | 191 (170–249) | 5.11 |
| Summaries, prompts of 492–1,006 tokens | 3 | 85 (80–93) | 124 (122–126) | 3.58 |
| Corrections, prompts of 416–986 tokens | 3 | 238 (145–465) | 552 (484–729) | 15.59 |
| Questions in Japanese, reasoning enabled | 4 | 78 (75–81) | 139 (134–143) | 3.60 |
| GSM8K, reasoning enabled | 8 | 97 (88–113) | 238 (171–394) | 6.19 |
| MT-Bench, reasoning enabled | 8 | 80 (76–84) | 133 (114–179) | 3.56 |
| All | 42 | 87 | 149 | 3.96 |

- The CPU load is 0.5 cores without and 1.1 cores with DFlash2.
- DFlash2 predicts Japanese text less often correctly than English text and code.
- With DFlash2 loaded, prefill of 512 to 3,500 tokens takes about 4% longer.
- The attention of both models takes longer in a long context, and the draft model processes the prompt once before its first prediction. With a prompt of 3,500 tokens, DFlash2 raises the decode speed from 76 to 85 tok/s, compared with 81 to 121 tok/s after a short question (greedy decoding).

### Conversations

Time of `Engine.read()` for a prompt of about 725 tokens followed by two short questions, two runs.

| Reasoning | Turn | Tokens in the context | Tokens processed | Time (s) |
|---|---:|---:|---:|---:|
| Disabled | 1 | 726 | 726 | 0.12 |
| Disabled | 2 | 785 | 25 | 0.04 |
| Disabled | 3 | 844 | 24 | 0.04 |
| Enabled | 1 | 725 | 725 | 0.12 |
| Enabled | 2 | 764 | 39 | 0.05 |
| Enabled | 3 | 802 | 38 | 0.05 |

### Memory

Loading the model with a context length of 4,096 reduced the free physical memory of the PC by 4.51 GB (10⁹ bytes).
