# LFM3-Direct

LFM3-1.7B inference engine for the AMD Ryzen AI NPU (XDNA 2), built on its own NPU kernels.

[日本語](docs/ja/README.md) · [How it works](docs/how-it-works.md)

- Runs [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (Q4_0) directly, without FastFlowLM or Ryzen AI Software.
- Offloads all matrix products, normalizations, short convolutions and the output layer to the NPU. Attention runs on the CPU.
- Reuses the KV cache and the convolution states across the turns of a conversation.

## Performance

| Metric | LFM3-Direct<br>NPU | FastFlowLM 1.0.17<br>NPU | llama.cpp b13721<br>CPU | llama.cpp b13721<br>integrated GPU (Vulkan) |
|---|---:|---:|---:|---:|
| Prefill, 128 tokens (s) | **0.08** | 0.46 | 0.52 | 0.19 |
| Prefill, 512 tokens (s) | **0.29** | 0.58 | 1.92 | 0.59 |
| Prefill, 1,024 tokens (s) | **0.60** | 0.80 | 3.88 | 1.17 |
| Prefill, 2,048 tokens (s) | 1.46 | **1.26** | 7.91 | 1.98 |
| Decode after 128 tokens (tok/s) | **59.9** | 43.0 | 36.8 | 48.1 |
| Decode after 1,024 tokens (tok/s) | **56.3** | 41.9 | 34.6 | 52.4 |
| CPU load (cores) | 0.1–0.8 | 0.2–0.4 | 4.7–6.7 | 0.5–1.2 |

Medians of 4 runs with 128 generated tokens on a Ryzen AI 7 PRO 350 (Radeon 860M), NPU power mode Performance. llama.cpp runs the same GGUF file.

[Method and all prompt lengths](docs/how-it-works.md#performance) · [Accuracy against transformers](docs/how-it-works.md#accuracy)

## Requirements

- Windows 11 on a processor with an XDNA 2 NPU. Tested on a Ryzen AI 7 PRO 350 with 32 GB of memory and NPU driver 32.0.20102.4480.
- About 3.5 GB of free memory with the default context of 4,096 tokens.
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

`requirements-build.txt` installs the compilers for the NPU, [mlir-aie](https://github.com/Xilinx/mlir-aie) 1.5.0 and [Peano](https://github.com/Xilinx/llvm-aie) (634 MB to download, 1.8 GB installed). `build.py` fetches the [XRT](https://github.com/Xilinx/XRT) SDK (71 MB) and replaces the files in `build/` in about 20 seconds.

## License

The code is available under the [MIT License](LICENSE). [NOTICE](NOTICE) lists the third-party code in the prebuilt files. The weights and the tokenizer are distributed by Liquid AI under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE).
