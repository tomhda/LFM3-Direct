# lfm3-direct

LFM3-1.7B inference engine for the AMD Ryzen AI NPU (XDNA 2), built on its own NPU kernels.

[日本語](docs/ja/README.md) · [How it works](docs/how-it-works.md)

- Runs [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (Q4_0) directly, without FastFlowLM or Ryzen AI Software.
- Offloads all matrix products, normalizations, short convolutions and the output layer to the NPU. Attention runs on the CPU.
- Reuses the KV cache and the convolution states across the turns of a conversation.

## Performance

| Prompt tokens | Prefill (s)<br>lfm3-direct | Prefill (s)<br>FastFlowLM 1.0.17 | Decode (tok/s)<br>lfm3-direct | Decode (tok/s)<br>FastFlowLM 1.0.17 |
|---:|---:|---:|---:|---:|
| 127 | 0.084 | 0.832 | 57.3 | 43.0 |
| 435 | 0.256 | 0.583 | 57.8 | 42.5 |
| 1,037 | 0.622 | 0.905 | 55.0 | 42.1 |

Medians of 6 runs with 128 generated tokens on a Ryzen AI 7 PRO 350, NPU power mode Performance.

[Measurements by context length and conversation turn](docs/how-it-works.md#performance) · [Accuracy against transformers](docs/how-it-works.md#accuracy)

## Requirements

- Windows 11 on a processor with an XDNA 2 NPU. Tested on a Ryzen AI 7 PRO 350 with 32 GB of memory and NPU driver 32.0.20102.4480.
- About 3.5 GB of free memory with the default context of 4,096 tokens.
- 64-bit Python 3.12.
- [Build Tools for Visual Studio](https://visualstudio.microsoft.com/downloads/) with the "Desktop development with C++" workload.

## Setup

```powershell
git clone https://github.com/tomhda/lfm3-direct.git
cd lfm3-direct
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-build.txt
.venv\Scripts\python download.py
.venv\Scripts\python build.py
```

`requirements-build.txt` installs the compilers for the NPU, [mlir-aie](https://github.com/Xilinx/mlir-aie) 1.5.0 and [Peano](https://github.com/Xilinx/llvm-aie) (634 MB to download, 1.8 GB installed). `download.py` fetches the weights and the tokenizer (1.1 GB). `build.py` fetches the [XRT](https://github.com/Xilinx/XRT) SDK (71 MB) and builds the NPU kernels and `engine.dll` in about 20 seconds.

## Usage

```powershell
.venv\Scripts\python chat.py "Why is the sky blue?"
```

Without a question, `chat.py` starts an interactive conversation.

| Input or option | Effect |
|---|---|
| `/new` | Start a new conversation |
| Empty line | Exit |
| `--no-think` | Disable reasoning |
| `--context` | Context length in tokens (default 4096) |
| `--max-tokens` | Maximum length of an answer (default 1024) |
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

## License

The code is available under the [MIT License](LICENSE). The weights and the tokenizer are distributed by Liquid AI under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE).
