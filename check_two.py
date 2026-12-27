"""Steps with two tokens must give the logits of single steps bit for bit, also after a wrong draft."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))
import numpy as np
from lfm3 import Drafts, Engine

START, COUNT = (0, 240, 700), 40  # 240: the sliding window fills up at 256
rng = np.random.default_rng(1)
engine = Engine(context=1024, drafts=False)


class Guess(Drafts):  # half of the guesses are right
    def guess(self, tokens):
        return ids[len(tokens)] if len(tokens) < len(ids) and rng.random() < 0.5 else int(rng.integers(1000, 60000))


def run(start, drafts):
    engine.reset()
    engine.drafts, engine.steps, engine.accepted = drafts, 0, 0
    if start:
        engine.read(ids[:start])
    logits = [engine.step(i).copy() for i in ids[start:start + COUNT]]
    return logits + [engine.prompt(ids[start + COUNT:]).copy()]  # a prompt right after a guess


for start in START:
    ids = [1, *rng.integers(1000, 60000, start + COUNT + 40).tolist()]
    single, two = run(start, None), run(start, Guess())
    equal = sum(np.array_equal(a.view(np.uint32), b.view(np.uint32)) for a, b in zip(single, two))
    print(f"position {start}: {equal} of {len(single)} logits equal, {engine.steps} steps for {COUNT} tokens", flush=True)
    if equal != len(single):
        raise SystemExit("steps with two tokens differ")
engine.close()
