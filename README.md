**OBSOLETE — No longer recommended.**

This implementation is no longer maintained. For fast LFM3-1.7B prompt processing on Ryzen AI NPUs, see [Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md), an independent project.

[Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md) is the better choice in every respect.

2026-12-27

| Ryzen AI 7 PRO 350 | LFM3-Direct | Artlite | Artlite speedup |
| --- | ---: | ---: | ---: |
| Prefill, 1,024 tokens | 606 ms (1,690 tok/s) | **141 ms (7,262 tok/s)** | **4.30×** |
| Prefill, 3,500 tokens | 2.98 s (1,174 tok/s) | **0.50 s (7,000 tok/s)** | **5.96×** |
| Generation after a 1,024-token prompt | **56.3 tok/s** | 54.2 tok/s | **0.96×** |
| Generation after a 3,500-token prompt | 49.4 tok/s | **53.3 tok/s** | **1.08×** |

## License

The code is available under the [MIT License](LICENSE). [NOTICE](NOTICE) lists the third-party code in the prebuilt files. The weights and the tokenizer are distributed by Liquid AI under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE).
