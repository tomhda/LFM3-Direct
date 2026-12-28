"""Steps with two tokens must give the logits of single steps bit for bit, also after a wrong draft. Earlier calls must not change later results."""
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

engine.drafts = Drafts()
LENGTHS = 9, 132  # single tokens and batches; the prompt program with the attention on the NPU


def read_all():
    logits = []
    for n in LENGTHS:
        engine.reset()
        logits += [engine.read(ids[:n]).copy(), engine.step(ids[n]).copy()]
    return logits


want = read_all()
engine.reset()
engine.read(ids[300:700])  # longer than the next ones
engine.follow(ids[700], ids[701:732])
again = read_all()
engine.reset()
engine.step(ids[20])  # a step without a saved state before the next read
again += read_all()
engine.reset()
again += [engine.read(np.repeat(np.array(ids[:9], np.int32), 2)[::2]).copy(), engine.step(ids[9]).copy(), *want[2:]]  # an array with gaps
for wrong in (-1, 128000, 2**40):
    try:
        engine.step(wrong)
        raise SystemExit(f"token {wrong} was accepted")
    except ValueError:
        pass
again += read_all()
if not all(np.array_equal(a, b) for a, b in zip(want * (len(again) // len(want)), again)):
    raise SystemExit("earlier calls change the result")
print("earlier calls: no effect")
engine.close()
