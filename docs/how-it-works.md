# How LFM3-Direct works

[Usage](../README.md) · [日本語](ja/how-it-works.md)

## Division of work

LFM3-1.7B has 24 layers: 13 with a short convolution (kernel size 7) and 11 with attention.

| Device | Work |
|---|---|
| NPU | All matrix products, RMSNorm, residual additions, SiLU gates and short convolutions of the 24 layers, and a 2-bit output layer |
| CPU (AVX-512) | Embedding lookup, attention with RoPE, the KV cache, and the recomputation of the largest logits |

One NPU run covers everything from the output of one attention layer to the input of the next. A forward pass takes 12 runs, for two consecutive tokens in decode or for 32 tokens in prefill.

## Files

| Path | Contents |
|---|---|
| [`npu/lfm3.cc`](../npu/lfm3.cc) | AIE2P kernels for decode |
| [`npu/prompt.cc`](../npu/prompt.cc) | AIE2P kernels for prefill |
| [`npu/product.py`](../npu/product.py) | Generates the assembly of the prefill matrix product from a modulo schedule |
| [`npu/simd.h`](../npu/simd.h), [`npu/layout.h`](../npu/layout.h) | Operations and data layouts shared by the kernels and the host |
| [`npu/graph.py`](../npu/graph.py), [`npu/prompt_graph.py`](../npu/prompt_graph.py) | Core placement, data movement and instruction streams (mlir-aie) |
| [`engine/engine.cpp`](../engine/engine.cpp) | GGUF loader, weight layout, XRT runs, attention |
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

### Output layer

The NPU computes the logits of the whole vocabulary with an output layer quantized to 2 bits. The CPU then recomputes at least the 512 largest ones with the Q6_K weights of the GGUF file and a float32 input. If the 50th largest recomputed value minus 4 times the error (root mean square) is below the smallest candidate, the CPU also recomputes the logits down to that value. The other logits remain approximations from the 2-bit weights. The logits of control tokens such as `<|im_end|>` are always recomputed.

The output layer takes 74 MB of transfers per forward pass, a quarter of what one byte per value would take.

## Prefill

Prefill uses a second xclbin with 32 cores. Two vertically adjacent cores form a pair, and each weight transfer serves 32 tokens.

- The weights arrive in the memory of the lower core. Both cores read them from there through shared memory, and each computes 16 tokens.
- A core keeps only its own rows of the residual stream and the current input of the product.
- After every 512 columns, two stages of memory tiles join the inputs from the 16 pairs and broadcast them to the 16 cores that work on the same tokens.
- Weights are stored in blocks of 32 rows × 256 columns (4,608 bytes) with 4-bit values and bfloat16 scales. The load instructions of the core expand the values to 8 bits. This layout takes 816 MB in addition to the decode weights.
- Two batches of 32 tokens are processed concurrently, one NPU run apart. While the NPU computes one batch, the CPU computes the attention of the other. The results are bit-identical to processing one batch at a time.
- The last token of a prompt runs through the decode path, which returns the logits.

## Context reuse

`Engine.read()` compares its argument with the tokens in the context and processes only the tokens after the common prefix. If the context continues differently, the engine returns to the end of the previous `read()`.

The KV cache needs no copy for this, because entries before the restored position stay valid. A short convolution depends on the previous 6 tokens. `read()` therefore saves the convolution states of the 13 layers (0.7 MB) and writes them back when it returns.

The chat template of LFM3 removes the reasoning from earlier answers. With reasoning enabled, the engine processes the previous answer again without it.

## Numerics

- The engine reads the Q4_0 weights of the GGUF file without requantization. Their scales are exactly representable in bfloat16.
- The output layer for the NPU is quantized from Q6_K to four levels (−1.5, −0.5, 0.5, 1.5) times a scale for every 64 values, which is their root mean square. The recomputation on the CPU uses the Q6_K values unchanged.
- Decode converts a 4-bit weight `q` to the bfloat16 value `128 + q` by combining it with `0x4300`. A correction from the sum of the inputs removes the offset.
- Decode rounds the inputs of matrix products to bfloat16. Prefill represents them as the sum of two bfp16 values, which share an exponent among 8 values and have 8-bit mantissas. Both accumulate in float32.
- Products of two float32 values are split into high and low bfloat16 parts.

When it loads a model, the engine compares every stage of the first NPU run and the output layer with a float32 computation on the CPU. It stops with an error if the relative L2 error reaches 0.01.

## Accuracy

[`check_model.py`](../check_model.py) compares the logits with the LFM3 layers of transformers, computed in float32 with the weights of the same GGUF file. It uses four prompts of 19 to 442 tokens with 232 tokens generated greedily after them, and a context of 4,000 tokens with 40 generated tokens.

| Processing | Positions | Same argmax | Relative L2 error of the 50 largest logits | Relative L2 error of all logits |
|---|---|---:|---:|---:|
| Decode only | 232 generated tokens | 232 / 232 | | |
| Decode only | All 744 positions | 734 / 744 | | 0.21–0.24 (every 8th position) |
| Prefill, then decode | 236 positions from the end of the prompts | 236 / 236 | 0.0010 | 0.21–0.23 |
| Prefill | Every 100th position up to 4,000, and 40 generated tokens | 80 / 80 | 0.0012 | 0.26 |

Errors are medians per prompt. Most of the error of all logits comes from the 2-bit approximation of the logits that are not recomputed.

The prefill test first processes other tokens and returns to a saved state, which covers context reuse. All 10 differences are in the 442-token prompt. In that prompt, rounding only the inputs of matrix products to bfloat16 in transformers changes the argmax at 7 positions, with a median relative L2 error of 0.0039.

## Performance

Measured on a Ryzen AI 7 PRO 350 with 32 GB of memory, Windows 11, NPU driver 32.0.20102.4480 and NPU power mode Performance.

### Comparison

Medians of 4 rounds. The rounds with 3,500 tokens compare LFM3-Direct and FastFlowLM. In every round the four engines ran one after another in rotated order with the same prompts, greedy decoding, 128 generated tokens, reasoning disabled and a context length of 4,096. Each run started a new process and processed a short prompt first. The ranges are in parentheses.

**Prefill (s)**

| Prompt tokens | LFM3-Direct v0.1.0 (NPU) | FastFlowLM (NPU) | llama.cpp (CPU) | llama.cpp (GPU) |
|---:|---:|---:|---:|---:|
| 64 | 0.051 (0.051–0.061) | 0.494 (0.472–0.522) | 0.269 (0.241–0.296) | 0.172 (0.166–0.201) |
| 128 | 0.080 (0.080–0.083) | 0.459 (0.451–0.464) | 0.517 (0.434–0.579) | 0.192 (0.189–0.209) |
| 256 | 0.149 (0.145–0.152) | 0.458 (0.450–0.462) | 0.971 (0.783–1.059) | 0.366 (0.334–0.404) |
| 512 | 0.286 (0.281–0.372) | 0.580 (0.572–0.587) | 1.919 (1.778–2.004) | 0.592 (0.532–0.598) |
| 1,024 | 0.597 (0.587–0.692) | 0.800 (0.788–0.804) | 3.880 (3.239–4.061) | 1.171 (1.125–1.411) |
| 2,048 | 1.458 (1.307–1.585) | 1.261 (1.232–1.273) | 7.906 (6.883–8.207) | 1.984 (1.825–2.001) |
| 3,500 | 2.974 (2.939–3.017) | 2.328 (2.325–2.355) |  |  |

**Decode (tok/s)**

| Prompt tokens | LFM3-Direct v0.1.0 (NPU) | FastFlowLM (NPU) | llama.cpp (CPU) | llama.cpp (GPU) |
|---:|---:|---:|---:|---:|
| 64 | 60.2 (57.2–60.9) | 42.6 (41.5–43.6) | 37.5 (35.9–48.5) | 56.5 (51.6–60.3) |
| 128 | 59.9 (55.5–60.5) | 43.0 (42.1–44.3) | 36.8 (35.3–46.2) | 48.1 (46.6–50.2) |
| 256 | 60.0 (56.4–60.4) | 42.6 (41.6–43.9) | 35.8 (35.2–44.5) | 59.9 (52.7–60.6) |
| 512 | 58.1 (52.1–59.3) | 42.4 (41.3–43.8) | 35.7 (34.7–41.6) | 55.1 (49.9–62.6) |
| 1,024 | 56.3 (53.8–57.4) | 41.9 (40.7–42.7) | 34.6 (34.3–41.1) | 52.4 (49.3–55.9) |
| 2,048 | 53.4 (49.9–53.9) | 40.6 (38.9–41.5) | 33.5 (33.0–38.0) | 49.1 (44.4–51.7) |
| 3,500 | 46.6 (46.2–49.2) | 39.5 (39.2–41.0) |  |  |

**CPU load (cores)**

| Prompt tokens | LFM3-Direct v0.1.0 (NPU) | FastFlowLM (NPU) | llama.cpp (CPU) | llama.cpp (GPU) |
|---:|---:|---:|---:|---:|
| 64 | <0.1 | 0.9 | 4.5 | 0.5 |
| 128 | 0.1 | 0.2 | 4.7 | 0.5 |
| 256 | 0.1 | 0.2 | 5.0 | 1.1 |
| 512 | 0.2 | 0.2 | 5.5 | 0.9 |
| 1,024 | 0.3 | 0.3 | 6.1 | 1.2 |
| 2,048 | 0.8 | 0.4 | 6.7 | 1.2 |
| 3,500 | 1.0 | 0.3 |  |  |

- **CPU load** is the CPU time of the process during prefill and decode, divided by the elapsed time.
- **FastFlowLM** ran `lfm3:1.7b` through `flm serve` with `--prefix-slots 0`. The values are `prefill_duration_ttft` and `decoding_speed_tps` from the API response. It processes prompts below 128 tokens on the CPU.
- **llama.cpp** b13721 ran the same GGUF file through `llama-server` with `cache_prompt` disabled. The values are `timings` from the API response. The CPU run used 4 threads for decode and 8 for prefill, the fastest of three settings. The GPU run used the Vulkan backend on the integrated Radeon 860M with all layers offloaded.
- **LFM3-Direct** values are the time of `Engine.read()` and the rate of `Engine.step()`.
- Windows execution speed throttling was disabled for all processes. The Windows power plan was Balanced on AC power.

The prefill time of LFM3-Direct includes attention on the CPU, which grows with the square of the prompt length. With 2,048 tokens or more, FastFlowLM has a shorter prefill time than v0.1.0.

### Decode by context length

Time of one forward pass in ms. Averages of 40 passes at each position, measured twice, with a newer version than v0.1.0 in the comparison above.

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

### Conversations

Time of `Engine.read()` for a table with 50 rows followed by two questions, two runs.

| Reasoning | Turn | Tokens in the context | Tokens processed | Time (s) |
|---|---:|---:|---:|---:|
| Disabled | 1 | 717 | 717 | 0.41 |
| Disabled | 2 | 796 | 19 | 0.04 |
| Disabled | 3 | 846 | 18 | 0.04 |
| Enabled | 1 | 716 | 716 | 0.41 |
| Enabled | 2 | 1,277 | 561 | 0.38–0.42 |
| Enabled | 3 | 1,308 | 31 | 0.04 |

### Memory

Loading the model with a context length of 4,096 reduced the free physical memory of the PC by 3.34 GB (10⁹ bytes).
