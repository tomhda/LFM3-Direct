# LFM3-Direct

> Development continues in [HIJU](https://github.com/tomhda/HIJU). This repository preserves LFM3-Direct and its releases.

LFM3-1.7B inference engine for the AMD Ryzen AI NPU (XDNA 2).

[日本語](docs/ja/README.md) · [How it works](docs/how-it-works.md)

It runs [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (Q4_0) directly on its own NPU kernels, without FastFlowLM or Ryzen AI Software.

## Performance

Ryzen AI 7 PRO 350 (Radeon 860M), NPU power mode Performance. With the power mode Default, the results of LFM3-Direct and Artlite differ by about 2% or less. All engines except FastFlowLM run the same GGUF file.

**Prefill**

| Tokens | LFM3-Direct<br>NPU | [Artlite](https://github.com/artlite-project/artlite) 7fdc7cc<br>NPU | FastFlowLM 1.0.17<br>NPU | llama.cpp b13721<br>CPU | llama.cpp b13721<br>integrated GPU (Vulkan) |
|---:|---:|---:|---:|---:|---:|
| 128 | 55 ms<br>2,340 tok/s | **40 ms**<br>3,200 tok/s | 459 ms<br>279 tok/s | 517 ms<br>248 tok/s | 192 ms<br>667 tok/s |
| 512 | 89 ms<br>5,740 tok/s | **78 ms**<br>6,540 tok/s | 580 ms<br>883 tok/s | 1,919 ms<br>267 tok/s | 592 ms<br>865 tok/s |
| 1,024 | **140 ms**<br>7,330 tok/s | **138 ms**<br>7,410 tok/s | 800 ms<br>1,280 tok/s | 3,880 ms<br>264 tok/s | 1,171 ms<br>874 tok/s |
| 3,500 | **439 ms**<br>7,980 tok/s | 480 ms<br>7,290 tok/s | 2,328 ms<br>1,500 tok/s |  |  |

**Total time of prefill and decode, decode speed**

| Prompt | Answer | LFM3-Direct | LFM3-Direct<br>+ DFlash2 | Artlite 7fdc7cc | FastFlowLM 1.0.17 | FastFlowLM 1.0.17<br>+ DSpark |
|---|---|---:|---:|---:|---:|---:|
| Question, 17–26 tokens | Explanation, 200 tokens | 2.49 s<br>81 tok/s | **1.66 s**<br>121 tok/s | 3.31 s<br>61 tok/s | 4.75 s<br>44 tok/s | 5.46 s<br>38 tok/s |
| Document, 512 tokens | Summary, 200 tokens | 2.35 s<br>88 tok/s | **1.52 s**<br>139 tok/s | 2.50 s<br>82 tok/s | 5.20 s<br>43 tok/s | 5.72 s<br>39 tok/s |
| Document, 1,024 tokens | Summary, 200 tokens | 2.38 s<br>89 tok/s | **1.62 s**<br>135 tok/s | 2.88 s<br>73 tok/s | 5.51 s<br>43 tok/s | 6.33 s<br>38 tok/s |
| Document, 3,500 tokens | Summary, 200 tokens | 3.04 s<br>76 tok/s | **2.80 s**<br>85 tok/s | 3.27 s<br>72 tok/s | 7.68 s<br>40 tok/s | 8.07 s<br>40 tok/s |
| Text to correct, 416 tokens | 380 tokens | 0.79 s<br>529 tok/s | **0.67 s**<br>641 tok/s | 2.23 s<br>176 tok/s | 9.43 s<br>43 tok/s | 10.56 s<br>38 tok/s |
| Code to rewrite, 986 tokens | 900 tokens | **0.95 s**<br>1,110 tok/s | **0.96 s**<br>1,100 tok/s | 4.73 s<br>196 tok/s | 22.08 s<br>42 tok/s | 15.51 s<br>62 tok/s |

Averages of 2 runs with greedy decoding, no repetition penalty and reasoning disabled. The average CPU load was 0.8 cores for LFM3-Direct, 1.4 cores with DFlash2 and 0.1 cores for Artlite. LFM3-Direct + DFlash2 uses speculative decoding ([`--draft`](#usage)). FastFlowLM is `lfm3:1.7b`; FastFlowLM + DSpark is `lfm3-dspark:1.7b`, which uses speculative decoding. FastFlowLM times are based on the durations returned by its API. Runs with an answer shorter than 200 tokens are scaled to 200 tokens. In "Code to rewrite", LFM3-Direct returned the code without the requested renaming, so this row shows the speed of writing 900 tokens of existing code.

[Results by prompt length, context length and type of answer](docs/how-it-works.md#performance) · [Accuracy against transformers](docs/how-it-works.md#accuracy)

## Requirements

- Windows 11 on a processor with an XDNA 2 NPU. Tested on a Ryzen AI 7 PRO 350 with 32 GB of memory and NPU driver 32.0.20102.4480.
- About 4.5 GB of free memory with the default context of 4,096 tokens, and 0.6 GB more with `--draft`.
- 64-bit Python 3.12.
- [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) (x64).

## Setup

```powershell
git clone https://github.com/tomhda/LFM3-Direct.git
cd LFM3-Direct
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python download.py
```

`download.py` fetches the weights and the tokenizer (1.1 GB) and the prebuilt NPU kernels and `engine.dll` from the [releases](https://github.com/tomhda/LFM3-Direct/releases). To compile them yourself, see [Build from source](#build-from-source).

To use speculative decoding, also download the draft model [LFM3-1.7B-DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF) (Q4_0, 232 MB):

```powershell
.venv\Scripts\python download.py --draft
```

## Usage

```powershell
.venv\Scripts\python chat.py "Why is the sky blue?"
```

Without a question, `chat.py` starts an interactive conversation.

| Input or option | Effect |
|---|---|
| `/new` | Start a new conversation |
| Ctrl+C | Stop the answer |
| Empty line | Exit |
| `--no-think` | Disable reasoning |
| `--draft` | Speculative decoding with DFlash2. Faster decode, 0.6 GB more memory and about twice the CPU load |
| `--context` | Context length in tokens (default 4096) |
| `--max-tokens` | Maximum length of an answer, including the reasoning (default: until the context is full) |
| `--temperature` | Sampling temperature (default 0.1); 0 selects greedy decoding |

When a conversation no longer fits in the context, the oldest questions and answers are removed.

### Python

```python
import sys
sys.path.insert(0, "engine")
from lfm3 import Engine
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("local/tokenizer.json")
prompt = "<|startoftext|><|im_start|>user\nWhat is the capital of Japan?<|im_end|>\n<|im_start|>assistant\n<think></think>"
engine = Engine(context=4096)
logits = engine.read(tokenizer.encode(prompt, add_special_tokens=False).ids)
answer = []
while (token := int(logits.argmax())) != 124900:  # <|im_end|>
    answer.append(token)
    logits = engine.step(token)
print(tokenizer.decode(answer))
engine.close()
```

`read()` takes the whole context and processes only the tokens that follow the part already held by the engine. `step()` appends one token.

### Accuracy check

```powershell
.venv\Scripts\python -m pip install -r requirements-check.txt
.venv\Scripts\python check_model.py
```

## Build from source

The build needs [Build Tools for Visual Studio](https://visualstudio.microsoft.com/downloads/) with the "Desktop development with C++" workload, and a folder whose path has only ASCII characters and no spaces.

```powershell
.venv\Scripts\python -m pip install -r requirements-build.txt
.venv\Scripts\python build.py
```

`requirements-build.txt` installs the compilers for the NPU, [mlir-aie](https://github.com/Xilinx/mlir-aie) 1.5.0 and [Peano](https://github.com/Xilinx/llvm-aie) (634 MB to download, 1.8 GB installed). `build.py` fetches the [XRT](https://github.com/Xilinx/XRT) SDK (71 MB) and replaces the files in `build/` in about 50 seconds.

## License

The code is available under the [MIT License](LICENSE). [NOTICE](NOTICE) lists the third-party code in the prebuilt files. The weights, the draft model and the tokenizer are distributed by Liquid AI under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE).
