# How lfm3-direct works

[Usage](../README.md) · [日本語](ja/how-it-works.md)

## Division of work

LFM3-1.7B has 24 layers: 13 with a short convolution (kernel size 7) and 11 with attention.

| Device | Work |
|---|---|
| NPU | All matrix products, RMSNorm, residual additions, SiLU gates and short convolutions of the 24 layers, and the output layer |
| CPU (AVX-512) | Embedding lookup, attention with RoPE, and the KV cache |

One NPU run covers everything from the output of one attention layer to the input of the next. A forward pass takes 12 runs, for one token in decode or for 32 tokens in prefill.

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

Decode uses 16 cores, two per column.

- Each of the two MM2S channels of a shim tile feeds one core with weights. The cores divide the rows of every matrix in units of 32.
- The weight stream also carries descriptions of the next operations, normalization weights and convolution states. A single xclbin therefore runs every layer.
- Four neighboring cores collect their results through shared memory. One memory tile joins the four groups and broadcasts them to all cores and to the host. Every core keeps the complete residual stream and builds the input of the next product itself.
- Four instruction streams (first, middle, last, and last without the output layer) set the length of the transfers.

## Prefill

Prefill uses a second xclbin with 32 cores. Two vertically adjacent cores form a pair, and each weight transfer serves 32 tokens.

- The weights arrive in the memory of the lower core. Both cores read them from there through shared memory, and each computes 16 tokens.
- A core keeps only its own rows of the residual stream and the current input of the product.
- After every 512 columns, two stages of memory tiles join the inputs from the 16 pairs and broadcast them to the 16 cores that work on the same tokens.
- Weights are stored in blocks of 32 rows × 256 columns (4,608 bytes) with 4-bit values and bfloat16 scales. The load instructions of the core expand the values to 8 bits. This layout takes 816 MB in addition to the decode weights.
- The last token of a prompt runs through the decode path, which returns the logits.

## Context reuse

`Engine.read()` compares its argument with the tokens in the context and processes only the tokens after the common prefix. If the context continues differently, the engine returns to the end of the previous `read()`.

The KV cache needs no copy for this, because entries before the restored position stay valid. A short convolution depends on the previous 6 tokens. `read()` therefore saves the convolution states of the 13 layers (0.7 MB) and writes them back when it returns.

The chat template of LFM3 removes the reasoning from earlier answers. With reasoning enabled, the engine processes the previous answer again without it.

## Numerics

- The engine reads the Q4_0 weights of the GGUF file without requantization. Their scales are exactly representable in bfloat16.
- The Q6_K output layer is expanded to one byte per value, with its scales rounded to bfloat16.
- Decode converts a weight `q` to the bfloat16 value `128 + q` by combining it with `0x4300`. A correction from the sum of the inputs removes the offset.
- Decode rounds the inputs of matrix products to bfloat16. Prefill represents them as the sum of two bfp16 values, which share an exponent among 8 values and have 8-bit mantissas. Both accumulate in float32.
- Products of two float32 values are split into high and low bfloat16 parts.

When it loads a model, the engine compares every stage of the first NPU run and the output layer with a float32 computation on the CPU. It stops with an error if the relative L2 error reaches 0.01.

## Accuracy

[`check_model.py`](../check_model.py) compares the logits with the LFM3 layers of transformers, computed in float32 with the weights of the same GGUF file. It uses four prompts of 19 to 442 tokens and 232 tokens generated greedily after them.

| Processing | Positions | Same argmax | Relative L2 error of the logits, median per prompt |
|---|---|---:|---:|
| Decode only | 232 generated tokens | 232 / 232 | |
| Decode only | All 744 positions | 734 / 744 | 0.0022–0.0038 (every 8th position) |
| Prefill, then decode | 236 positions from the end of the prompts | 236 / 236 | 0.0024–0.0028 |

The prefill test first processes other tokens and returns to a saved state, which covers context reuse. All 10 differences are in the 442-token prompt. In that prompt, rounding only the inputs of matrix products to bfloat16 in transformers changes the argmax at 7 positions, with a median relative L2 error of 0.0039.

## Performance

Measured on a Ryzen AI 7 PRO 350 with 32 GB of memory, Windows 11, NPU driver 32.0.20102.4480 and NPU power mode Performance.

### Comparison with FastFlowLM

Medians of 6 runs, with the range in parentheses. The two engines ran alternately with the same prompts, greedy decoding, 128 generated tokens, reasoning disabled and a context length of 4,096. Each run started a new process and processed a short prompt first.

| Prompt tokens | Metric | lfm3-direct | FastFlowLM 1.0.17 |
|---:|---|---:|---:|
| 127 | Prefill (s) | 0.084 (0.079–0.085) | 0.832 (0.808–0.916) |
| 435 | Prefill (s) | 0.256 (0.243–0.370) | 0.583 (0.575–0.595) |
| 1,037 | Prefill (s) | 0.622 (0.605–0.643) | 0.905 (0.889–1.241) |
| 127 | Decode (tok/s) | 57.3 (56.9–60.4) | 43.0 (41.7–44.3) |
| 435 | Decode (tok/s) | 57.8 (55.2–59.8) | 42.5 (39.5–44.0) |
| 1,037 | Decode (tok/s) | 55.0 (53.6–57.0) | 42.1 (40.3–43.2) |

FastFlowLM ran `lfm3:1.7b` through `flm serve` with `--prefix-slots 0`. Its values are `prefill_duration_ttft` and `decoding_speed_tps` from the API response. The values of lfm3-direct are the time of `Engine.read()` and the rate of `Engine.step()`. Windows execution speed throttling was disabled for both processes.

### Decode by context length

32 tokens at each position, two runs.

| Position | tok/s | NPU (ms/token) | Attention (ms/token) |
|---:|---:|---:|---:|
| 128 | 60.2–61.6 | 15.6–16.0 | 0.3 |
| 512 | 58.8–60.0 | 15.6–15.9 | 0.7–0.8 |
| 1,024 | 56.6–58.0 | 15.7–16.0 | 1.2–1.3 |
| 2,048 | 53.7–54.2 | 15.9–16.0 | 2.2–2.3 |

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
