**開発終了・新規利用非推奨**

開発を終了しました。Ryzen AI NPUでLFM3-1.7Bの入力を高速に処理する別の実装として、[Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md) があります。

あらゆる点で [Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md) のほうが優れた選択肢です。

2026-12-27

| Ryzen AI 7 PRO 350 | LFM3-Direct | Artlite | Artliteの速度倍率 |
| --- | ---: | ---: | ---: |
| 入力処理、1,024トークン | 606 ms (1,690 tok/s) | **141 ms (7,262 tok/s)** | **4.30×** |
| 入力処理、3,500トークン | 2.98 s (1,174 tok/s) | **0.50 s (7,000 tok/s)** | **5.96×** |
| 1,024トークン入力後の生成 | **56.3 tok/s** | 54.2 tok/s | **0.96×** |
| 3,500トークン入力後の生成 | 49.4 tok/s | **53.3 tok/s** | **1.08×** |

## ライセンス

コードは [MIT License](../../LICENSE)。ビルド済みファイルに含まれる第三者のコードは [NOTICE](../../NOTICE) に示す。重みとトークナイザーは、Liquid AI が [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) で配布している。
