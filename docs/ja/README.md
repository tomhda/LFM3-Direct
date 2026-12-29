# LFM3-Direct

> 開発は [HIJU](https://github.com/tomhda/HIJU) で継続しています。ここでは LFM3-Direct のソースコードと旧版の配布ファイルを保管しています。

AMD Ryzen AI NPU（XDNA 2）向けの LFM3-1.7B 専用推論エンジン。

[English](../../README.md) · [仕組み](how-it-works.md)

[LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)（Q4_0）を直接読み込む。NPU カーネルは独自の実装で、FastFlowLM と Ryzen AI Software を必要としない。

## 性能

Ryzen AI 7 PRO 350（Radeon 860M）、NPU の電源モード Performance。LFM3-Direct と Artlite は、電源モード Default でも差が約 2% 以内。FastFlowLM 以外は同じ GGUF を使う。

**prefill**

| トークン数 | LFM3-Direct<br>NPU | [Artlite](https://github.com/artlite-project/artlite) 7fdc7cc<br>NPU | FastFlowLM 1.0.17<br>NPU | llama.cpp b13721<br>CPU | llama.cpp b13721<br>内蔵 GPU（Vulkan） |
|---:|---:|---:|---:|---:|---:|
| 128 | 55 ms<br>2,340 tok/s | **40 ms**<br>3,200 tok/s | 459 ms<br>279 tok/s | 517 ms<br>248 tok/s | 192 ms<br>667 tok/s |
| 512 | 89 ms<br>5,740 tok/s | **78 ms**<br>6,540 tok/s | 580 ms<br>883 tok/s | 1,919 ms<br>267 tok/s | 592 ms<br>865 tok/s |
| 1,024 | **140 ms**<br>7,330 tok/s | **138 ms**<br>7,410 tok/s | 800 ms<br>1,280 tok/s | 3,880 ms<br>264 tok/s | 1,171 ms<br>874 tok/s |
| 3,500 | **439 ms**<br>7,980 tok/s | 480 ms<br>7,290 tok/s | 2,328 ms<br>1,500 tok/s |  |  |

**prefill と decode の合計時間、decode の速度**

| プロンプト | 回答 | LFM3-Direct | LFM3-Direct<br>+ DFlash2 | Artlite 7fdc7cc | FastFlowLM 1.0.17 | FastFlowLM 1.0.17<br>+ DSpark |
|---|---|---:|---:|---:|---:|---:|
| 17〜26 トークンの質問 | 説明文 200 トークン | 2.49 秒<br>81 tok/s | **1.66 秒**<br>121 tok/s | 3.31 秒<br>61 tok/s | 4.75 秒<br>44 tok/s | 5.46 秒<br>38 tok/s |
| 512 トークンの文書 | 要約 200 トークン | 2.35 秒<br>88 tok/s | **1.52 秒**<br>139 tok/s | 2.50 秒<br>82 tok/s | 5.20 秒<br>43 tok/s | 5.72 秒<br>39 tok/s |
| 1,024 トークンの文書 | 要約 200 トークン | 2.38 秒<br>89 tok/s | **1.62 秒**<br>135 tok/s | 2.88 秒<br>73 tok/s | 5.51 秒<br>43 tok/s | 6.33 秒<br>38 tok/s |
| 3,500 トークンの文書 | 要約 200 トークン | 3.04 秒<br>76 tok/s | **2.80 秒**<br>85 tok/s | 3.27 秒<br>72 tok/s | 7.68 秒<br>40 tok/s | 8.07 秒<br>40 tok/s |
| 416 トークンの文章の修正 | 380 トークン | 0.79 秒<br>529 tok/s | **0.67 秒**<br>641 tok/s | 2.23 秒<br>176 tok/s | 9.43 秒<br>43 tok/s | 10.56 秒<br>38 tok/s |
| 986 トークンのコードの書き写し | 900 トークン | **0.95 秒**<br>1,110 tok/s | **0.96 秒**<br>1,100 tok/s | 4.73 秒<br>196 tok/s | 22.08 秒<br>42 tok/s | 15.51 秒<br>62 tok/s |

貪欲法、繰り返しペナルティなし、思考モード無効で測定した 2 回の平均。平均の CPU 負荷は、LFM3-Direct が 0.8 コア、DFlash2 の使用時が 1.4 コア、Artlite が 0.1 コア。LFM3-Direct + DFlash2 は投機的デコードを使う（[`--draft`](#使い方)）。FastFlowLM は `lfm3:1.7b`、FastFlowLM + DSpark は投機的デコードを使う `lfm3-dspark:1.7b`。FastFlowLM の値は API が返す時間から求めた。回答が 200 トークンより短い回は、200 トークンの時間に換算した。「コードの書き写し」では、LFM3-Direct は指示された改名をせずに元のコードを返した。この行は、既存のコード 900 トークンを書き出す速さを示す。

[プロンプト長、コンテキスト長、回答の種類ごとの結果](how-it-works.md#性能) · [transformers との精度の比較](how-it-works.md#精度)

## 必要な環境

- XDNA 2 の NPU を搭載した Windows 11 の PC。Ryzen AI 7 PRO 350、メモリ 32 GB、NPU ドライバー 32.0.20102.4480 で検証している。
- 約 4.5 GB の空きメモリ（コンテキスト長が既定の 4,096 トークンの場合）。`--draft` を使う場合はさらに 0.6 GB。
- 64 ビット版の Python 3.12。
- [Microsoft Visual C++ 再頒布可能パッケージ](https://learn.microsoft.com/ja-jp/cpp/windows/latest-supported-vc-redist)（x64）。

## セットアップ

```powershell
git clone https://github.com/tomhda/LFM3-Direct.git
cd LFM3-Direct
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python download.py
```

`download.py` は、重みとトークナイザー（1.1 GB）と、ビルド済みの NPU カーネルと `engine.dll`（[リリース](https://github.com/tomhda/LFM3-Direct/releases)）を取得する。自分でコンパイルする手順は「[ソースからのビルド](#ソースからのビルド)」にある。

投機的デコードを使う場合は、ドラフトモデル [LFM3-1.7B-DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF)（Q4_0、232 MB）も取得する。

```powershell
.venv\Scripts\python download.py --draft
```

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
| `--draft` | DFlash2 による投機的デコードを使う。decode が速くなり、メモリが 0.6 GB 増え、CPU 負荷は約 2 倍になる |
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

`requirements-build.txt` は、NPU 用のコンパイラである [mlir-aie](https://github.com/Xilinx/mlir-aie) 1.5.0 と [Peano](https://github.com/Xilinx/llvm-aie) をインストールする（ダウンロード 634 MB、インストール後 1.8 GB）。`build.py` は [XRT](https://github.com/Xilinx/XRT) の SDK（71 MB）を取得し、約 50 秒で `build/` のファイルを置き換える。

## ライセンス

コードは [MIT License](../../LICENSE)。ビルド済みファイルに含まれる第三者のコードは [NOTICE](../../NOTICE) に示す。重み、ドラフトモデル、トークナイザーは、Liquid AI が [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) で配布している。
