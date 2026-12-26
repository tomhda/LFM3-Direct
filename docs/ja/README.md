# lfm3-direct

自作の NPU カーネルで LFM3-1.7B を実行する、AMD Ryzen AI NPU（XDNA 2）向けの推論エンジン。

[English](../../README.md) · [仕組み](how-it-works.md)

- [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)（Q4_0）を直接読み込む。FastFlowLM と Ryzen AI Software を必要としない。
- すべての行列積、正規化、短い畳み込みと出力層を NPU にオフロードする。Attention は CPU で実行する。
- 会話のターンをまたいで、KV キャッシュと畳み込みの状態を再利用する。

## 性能

| 指標 | lfm3-direct<br>NPU | FastFlowLM 1.0.17<br>NPU | llama.cpp b13721<br>CPU | llama.cpp b13721<br>内蔵 GPU（Vulkan） |
|---|---:|---:|---:|---:|
| prefill、128 トークン（秒） | **0.08** | 0.46 | 0.52 | 0.19 |
| prefill、512 トークン（秒） | **0.29** | 0.58 | 1.92 | 0.59 |
| prefill、1,024 トークン（秒） | **0.60** | 0.80 | 3.88 | 1.17 |
| prefill、2,048 トークン（秒） | 1.46 | **1.26** | 7.91 | 1.98 |
| decode、128 トークンの後（tok/s） | **59.9** | 43.0 | 36.8 | 48.1 |
| decode、1,024 トークンの後（tok/s） | **56.3** | 41.9 | 34.6 | 52.4 |
| CPU 負荷（コア数） | 0.1〜0.8 | 0.2〜0.4 | 4.7〜6.7 | 0.5〜1.2 |

Ryzen AI 7 PRO 350（Radeon 860M）、NPU の電源モード Performance で、128 トークンを生成した 4 回の中央値。llama.cpp は同じ GGUF を使う。

[測定方法とすべてのプロンプト長の結果](how-it-works.md#性能) · [transformers との精度の比較](how-it-works.md#精度)

## 必要な環境

- XDNA 2 の NPU を搭載した Windows 11 の PC。Ryzen AI 7 PRO 350、メモリ 32 GB、NPU ドライバー 32.0.20102.4480 で検証している。
- 約 3.5 GB の空きメモリ（コンテキスト長が既定の 4,096 トークンの場合）。
- 64 ビット版の Python 3.12。
- [Microsoft Visual C++ 再頒布可能パッケージ](https://learn.microsoft.com/ja-jp/cpp/windows/latest-supported-vc-redist)（x64）。

## セットアップ

```powershell
git clone https://github.com/tomhda/lfm3-direct.git
cd lfm3-direct
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python download.py
```

`download.py` は、重みとトークナイザー（1.1 GB）と、ビルド済みの NPU カーネルと `engine.dll`（[リリース](https://github.com/tomhda/lfm3-direct/releases)）を取得する。自分でコンパイルする手順は「[ソースからのビルド](#ソースからのビルド)」にある。

## 使い方

```powershell
.venv\Scripts\python chat.py "空が青いのはなぜですか？"
```

質問を付けずに起動すると対話モードになる。

| 入力・オプション | 動作 |
|---|---|
| `/new` | 新しい会話を始める |
| Ctrl+C | 回答を止める |
| 空行 | 終了する |
| `--no-think` | 思考モードを無効にする |
| `--context` | コンテキスト長（既定 4096） |
| `--max-tokens` | 思考を含む 1 回の回答の最大トークン数（既定はコンテキストの上限まで） |
| `--temperature` | サンプリングの temperature（既定 0.1）。0 で貪欲法になる |

会話がコンテキストに収まらなくなると、古い質問と回答から順に外す。

### Python

```python
import sys
sys.path.insert(0, "engine")
from lfm3 import Engine
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("local/tokenizer.json")
prompt = "<|startoftext|><|im_start|>user\n日本の首都はどこですか？<|im_end|>\n<|im_start|>assistant\n<think></think>"
engine = Engine(context=4096)
logits = engine.read(tokenizer.encode(prompt, add_special_tokens=False).ids)
answer = []
while (token := int(logits.argmax())) != 124900:  # <|im_end|>
    answer.append(token)
    logits = engine.step(token)
print(tokenizer.decode(answer))
engine.close()
```

`read()` はコンテキスト全体を受け取り、エンジンが保持している部分に続くトークンだけを処理する。`step()` は 1 トークンを追加する。

### 精度の検証

```powershell
.venv\Scripts\python -m pip install -r requirements-check.txt
.venv\Scripts\python check_model.py
```

## ソースからのビルド

ビルドには、「C++ によるデスクトップ開発」を含む [Build Tools for Visual Studio](https://visualstudio.microsoft.com/ja/downloads/) が必要。フォルダーのパスには、ASCII 文字だけを使い、空白を含めない。

```powershell
.venv\Scripts\python -m pip install -r requirements-build.txt
.venv\Scripts\python build.py
```

`requirements-build.txt` は、NPU 用のコンパイラである [mlir-aie](https://github.com/Xilinx/mlir-aie) 1.5.0 と [Peano](https://github.com/Xilinx/llvm-aie) をインストールする（ダウンロード 634 MB、インストール後 1.8 GB）。`build.py` は [XRT](https://github.com/Xilinx/XRT) の SDK（71 MB）を取得し、約 20 秒で `build/` のファイルを置き換える。

## ライセンス

コードは [MIT License](../../LICENSE)。ビルド済みファイルに含まれる第三者のコードは [NOTICE](../../NOTICE) に示す。重みとトークナイザーは、Liquid AI が [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) で配布している。
