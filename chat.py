"""Ask LFM3-1.7B on the NPU engine. Every question starts from an empty context."""
import argparse, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))
import numpy as np
from tokenizers import Tokenizer
from lfm3 import Engine

STOP = 124900


def sample(logits, seen, rng, temperature, top_k=50, penalty=1.1):
    y = logits.copy()
    ids = np.fromiter(seen, int)
    y[ids] = np.where(y[ids] > 0, y[ids] / penalty, y[ids] * penalty)
    if temperature == 0:
        return int(y.argmax())
    top = np.argpartition(y, -top_k)[-top_k:]
    p = np.exp((y[top] - y[top].max()) / temperature)
    return int(rng.choice(top, p=p / p.sum()))


def answer(engine, tok, question, args):
    ids = tok.encode(f"<|startoftext|><|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
                     + ("<think></think>" if args.no_think else "<think>"), add_special_tokens=False).ids
    engine.reset()
    start = time.perf_counter()
    y = engine.prompt(ids)
    ready, out, shown, rng = time.perf_counter(), [], "", np.random.default_rng(args.seed)
    while len(out) < args.max_tokens and len(ids) + len(out) < args.context:
        token = sample(y, {*ids, *out}, rng, args.temperature)
        if token == STOP:
            break
        out.append(token)
        text = tok.decode(out, skip_special_tokens=False)
        if not text.endswith("\ufffd"):  # wait for the rest of a multi-token character
            print(text[len(shown):], end="", flush=True)
            shown = text
        y = engine.step(token)
    done = time.perf_counter()
    print(f"\n[入力 {len(ids)} トークン {ready - start:.2f} 秒、生成 {len(out)} トークン {len(out) / (done - ready):.1f} tok/s]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="*")
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    engine = Engine(context=args.context)
    tok = Tokenizer.from_file(str(ROOT / "local/tokenizer.json"))
    if args.question:
        answer(engine, tok, " ".join(args.question), args)
    else:
        while question := input("\n> ").strip():
            answer(engine, tok, question, args)
    engine.close()
