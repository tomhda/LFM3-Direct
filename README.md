# LFM3-Direct

LFM3-1.7B inference engine for the AMD Ryzen AI NPU (XDNA 2).

[日本語](docs/ja/README.md) · [How it works](docs/how-it-works.md)

It runs [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (Q4_0) directly on its own NPU kernels, without FastFlowLM or Ryzen AI Software.

## Performance

Ryzen AI 7 PRO 350 (Radeon 860M), NPU power mode Performance. All engines except FastFlowLM run the same GGUF file.

**Prefill**

| Tokens | LFM3-Direct<br>NPU | [Artlite](https://github.com/artlite-project/artlite) 713e557<br>NPU | FastFlowLM 1.0.17<br>NPU | llama.cpp b13721<br>CPU | llama.cpp b13721<br>integrated GPU (Vulkan) |
|---:|---:|---:|---:|---:|---:|
| 128 | 55 ms<br>2,330 tok/s | **38 ms**<br>3,370 tok/s | 459 ms<br>279 tok/s | 517 ms<br>248 tok/s | 192 ms<br>667 tok/s |
| 512 | 93 ms<br>5,510 tok/s | **80 ms**<br>6,400 tok/s | 580 ms<br>883 tok/s | 1,919 ms<br>267 tok/s | 592 ms<br>865 tok/s |
| 1,024 | 149 ms<br>6,870 tok/s | **138 ms**<br>7,420 tok/s | 800 ms<br>1,280 tok/s | 3,880 ms<br>264 tok/s | 1,171 ms<br>874 tok/s |
| 3,500 | **479 ms**<br>7,310 tok/s | **491 ms**<br>7,130 tok/s | 2,328 ms<br>1,500 tok/s |  |  |

**Total time of prefill and decode, decode speed**

| Prompt | Answer | LFM3-Direct | Artlite 713e557 | FastFlowLM 1.0.17 | FastFlowLM 1.0.17<br>+ DSpark |
|---|---|---:|---:|---:|---:|
| Question, 17–26 tokens | Explanation, 200 tokens | **2.50 s**<br>81 tok/s | 3.43 s<br>59 tok/s | 4.75 s<br>44 tok/s | 5.46 s<br>38 tok/s |
| Document, 512 tokens | Summary, 200 tokens | **2.33 s**<br>89 tok/s | 2.58 s<br>79 tok/s | 5.20 s<br>43 tok/s | 5.72 s<br>39 tok/s |
| Document, 1,024 tokens | Summary, 200 tokens | **2.38 s**<br>89 tok/s | 3.00 s<br>70 tok/s | 5.51 s<br>43 tok/s | 6.33 s<br>38 tok/s |
| Document, 3,500 tokens | Summary, 200 tokens | **3.10 s**<br>75 tok/s | 3.31 s<br>71 tok/s | 7.68 s<br>40 tok/s | 8.07 s<br>40 tok/s |
| Text to correct, 416 tokens | 380 tokens | **0.79 s**<br>532 tok/s | 2.25 s<br>175 tok/s | 9.43 s<br>43 tok/s | 10.56 s<br>38 tok/s |
| Code to edit, 986 tokens | 900 tokens | **0.97 s**<br>1,090 tok/s | 4.75 s<br>195 tok/s | 22.08 s<br>42 tok/s | 15.51 s<br>62 tok/s |

Averages of 2 runs with greedy decoding, no repetition penalty and reasoning disabled. FastFlowLM is `lfm3:1.7b`; FastFlowLM + DSpark is `lfm3-dspark:1.7b`, which uses speculative decoding. FastFlowLM times are based on the durations returned by its API. Runs with an answer shorter than 200 tokens are scaled to 200 tokens.

[Results by prompt length, context length and type of answer](docs/how-it-works.md#performance) · [Accuracy against transformers](docs/how-it-works.md#accuracy)

## Requirements

- Windows 11 on a processor with an XDNA 2 NPU. Tested on a Ryzen AI 7 PRO 350 with 32 GB of memory and NPU driver 32.0.20102.4480.
- About 4.5 GB of free memory with the default context of 4,096 tokens.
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
| `--draft` | Speculative decoding with DFlash2. Faster decode, 0.3–0.5 GB more memory and about twice the CPU load |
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
