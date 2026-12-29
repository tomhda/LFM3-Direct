"""Answers with the draft model must be the same as answers that follow() computes one token at a time. Needs: python download.py --draft"""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]
import numpy as np
from tokenizers import Tokenizer
import chat
from lfm3 import Engine

QUESTIONS = ["Write a Python class for a least-recently-used cache with get and put methods.", "日本の四季について、海外の友人に紹介する文章を書いてください。",
             "A shop sells pens for $3 and notebooks for $5. Mia buys 4 pens and 7 notebooks and pays with a $100 bill. How much change does she get?"]
CONTEXT, LONG, COUNT = 2048, 1700, 200
tok = Tokenizer.from_file(str(ROOT / "local/tokenizer.json"))
engine = Engine(context=CONTEXT, drafts=False, draft_model=ROOT / "local/draft.gguf")
guesses, numbers = engine.guesses, np.random.default_rng(1).random(CONTEXT + 32)


class Fixed:  # the same random number for the same position
    def random(self, count):
        return numbers[len(engine.tokens):][:count]

    def choice(self, tokens, p):
        return tokens[min(np.searchsorted(np.cumsum(p), numbers[len(engine.tokens) - 1]), len(tokens) - 1)]


def answer(ids, limit, temperature, draft):
    talk = chat.Chat(engine, tok, argparse.Namespace(temperature=temperature, seed=0))
    talk.rng = Fixed()
    engine.guesses = guesses if draft else lambda *_: ([], [])
    if not draft:
        talk.copies.draft = lambda *_: []
    before = engine.steps
    tokens = list(talk.answer(engine.read(ids), ids, limit, chat.THINK in ids and chat.END_THINK not in ids))
    return tokens, engine.steps - before


def compare(name, ids, limit, temperature, more=None):
    """more: the next question of the conversation"""
    results = []
    for draft in True, False:
        engine.reset()
        tokens, runs = answer(ids, limit, temperature, draft)
        if more:
            tokens, runs = answer(ids + tokens + more, limit, temperature, draft)
        results.append((tokens, runs))
    (a, fast), (b, slow) = results
    print(f"{name}, temperature {temperature}: {len(b)} tokens, {fast} runs instead of {slow}, {'equal' if a == b else 'different'}", flush=True)
    if a != b or fast > 0.8 * slow:
        raise SystemExit("the draft model changes the answer" if a != b else "the guesses do not help")


def question(text, think):
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>" + "</think>" * (not think), add_special_tokens=False).ids


start = tok.encode("<|startoftext|>", add_special_tokens=False).ids
for temperature in 0, 0.1, 0.7:
    for text in QUESTIONS:
        compare(text[:24], start + question(text, "Mia" in text), COUNT, temperature)
cut = [question(text, False) for text in QUESTIONS]
compare("second question", start + cut[0], 61, 0.1, tok.encode("<|im_end|>\n", add_special_tokens=False).ids + cut[1])
text = tok.encode((ROOT / "engine/engine.cpp").read_text(encoding="utf-8"), add_special_tokens=False).ids[:LONG]
chat.STOP = -1  # write until the context is full
compare("full context", start + text, CONTEXT - LONG - 1, 0.1)
if engine.recovered:
    raise SystemExit(f"the NPU had to be opened again: {engine.failure}")
engine.close()
