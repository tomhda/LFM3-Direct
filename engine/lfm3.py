"""Python binding for build/engine.dll."""
import ctypes as c
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("conv_in", "conv_out", "ffn", "attn_in", "head", "prompt", "prefill")
VOCAB = 128000


def token_ids(tokens):
    """The tokens as an array for the engine."""
    ids = np.asarray(tokens)
    if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= VOCAB:
        raise ValueError(f"expected at least one token, with numbers from 0 to {VOCAB - 1}")
    return np.ascontiguousarray(ids, np.int32)


class Drafts:
    """Guesses the next token: the one that came the last time after the same 3, 2 or 1 tokens."""
    LONGEST, LIMIT = 3, 500_000  # tokens to compare, entries

    def __init__(self):
        self.after = {}
        self.rate = [0, 0.2, 0.4, 0.55]  # how often the guesses were right lately, by the number of equal tokens
        self.last = None

    def learn(self, tokens, start):
        """Learn tokens[start:]."""
        if len(self.after) > self.LIMIT:
            self.after.clear()
        for i in range(max(start, 1), len(tokens)):
            for n in range(1, min(i, self.LONGEST) + 1):
                self.after[tuple(tokens[i - n:i])] = tokens[i]

    def guess(self, tokens):
        """The guess for the token after `tokens`, or None if it is not worth the time."""
        for n in range(min(len(tokens), self.LONGEST), 0, -1):
            token = self.after.get(tuple(tokens[-n:]))
            if token is not None:
                self.last = n, token
                # A second token takes longer in a long context.
                return token if self.rate[n] > 0.02 + 6e-5 * len(tokens) else None
        return None

    def check(self, token):
        """Tell which token came after the last guess()."""
        if self.last:
            n, guess = self.last
            self.rate[n] += ((guess == token) - self.rate[n]) / 50
            self.last = None


class Copies:
    """Guesses several tokens for Engine.follow(): the ones behind the last place with the same 4 tokens or more. The prompt is such a place
    when the answer repeats a part of it."""
    SHORTEST, LONGEST, MOST = 4, 24, 31  # equal tokens, guesses

    def __init__(self):
        self.places, self.known = {}, []
        self.right = [2.0, 4.0, 10.0]  # how many guesses were right lately, behind 4, 6 and 10 equal tokens
        self.kind = self.count = 0  # of the last draft

    def draft(self, tokens, most=MOST):
        """The guesses for the tokens behind `tokens`, or []."""
        n = self.SHORTEST
        if self.known != tokens[:len(self.known)]:
            self.places, self.known = {}, []
        for i in range(max(n, len(self.known) + 1), len(tokens) + 1):
            self.places.setdefault(tuple(tokens[i - n:i]), []).append(i)
        self.known = list(tokens)
        best, size = None, 0
        for at in self.places.get(tuple(tokens[-n:]), [])[-17:-1]:
            same = n
            while same < self.LONGEST and at > same and tokens[at - same - 1] == tokens[len(tokens) - same - 1]:
                same += 1
            if same >= size:
                best, size = at, same
        if best is None:
            return []
        self.kind = kind = (size >= 6) + (size >= 10)
        count = min(int(2 + 2 * self.right[kind]), self.MOST)
        # follow() has to be faster than this many single tokens. Its time grows with the guesses and with the context.
        if self.right[kind] + 1 < 1.75 + 0.012 * count + len(tokens) * (2e-4 + 7e-6 * count):
            self.right[kind] += 0.05
            return []
        guesses = tokens[best:best + min(most, count)]
        self.count = len(guesses)
        return guesses

    def check(self, right):
        """Tell how many guesses of the last draft were right."""
        old = self.right[self.kind]
        self.right[self.kind] += ((right if right < self.count else max(right, old) + 4) - old) / 4


class Engine:
    """One conversation. Use it from one thread at a time."""

    # Idle OpenMP threads must sleep: spinning slows the NPU runs.
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")

    def __init__(self, model=ROOT / "local/model.gguf", context=4096, threads=4, drafts=True, draft_model=None):
        try:
            d = self.dll = c.CDLL(str(ROOT / "build/engine.dll"))
        except OSError as e:
            raise RuntimeError("cannot load engine.dll. It needs the NPU driver and the Microsoft Visual C++ Redistributable (x64)") from e
        if not hasattr(d, "lfm3_follow_tree"):
            raise RuntimeError("the files in build/ belong to another version: python build.py")
        d.lfm3_error.restype = c.c_char_p
        d.lfm3_open.restype = c.c_void_p
        d.lfm3_open.argtypes = [c.c_char_p, c.c_char_p, c.c_int, c.c_int]
        d.lfm3_open_draft.restype = c.c_void_p
        d.lfm3_open_draft.argtypes = [*d.lfm3_open.argtypes, c.c_char_p]
        d.lfm3_draft.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_int]
        d.lfm3_step.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p]
        d.lfm3_prompt.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
        d.lfm3_last.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p]
        d.lfm3_follow.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_int, c.c_int, c.c_float, c.c_float, c.c_void_p]
        d.lfm3_follow_tree.argtypes = d.lfm3_follow.argtypes[:2] + [c.c_void_p] + d.lfm3_follow.argtypes[2:]
        d.lfm3_restore.argtypes = [c.c_void_p, c.c_int, c.c_void_p]
        d.lfm3_reset.argtypes = d.lfm3_close.argtypes = d.lfm3_back.argtypes = [c.c_void_p]
        d.lfm3_times.argtypes = d.lfm3_test.argtypes = d.lfm3_save.argtypes = d.lfm3_second.argtypes = [c.c_void_p, c.c_void_p]
        self.arguments = str(model).encode(), str(ROOT / "build").encode(), context, threads
        self.draft_model = draft_model and str(draft_model).encode()
        self.recovered, self.failure = 0, None  # how often the NPU had to be opened again, and why the last time
        self._open()
        self.logits = np.empty(VOCAB, np.float32)
        self.states = np.empty(d.lfm3_saved_floats(), np.float32)
        self.context, self.drafts = context, Drafts() if drafts else None
        self.steps = self.accepted = 0  # runs of step(), and how often it had the logits already
        self.reset()

    def _open(self):
        for _ in range(2):  # the first run after an NPU error can fail too
            self.handle = self.dll.lfm3_open_draft(*self.arguments, self.draft_model) if self.draft_model else self.dll.lfm3_open(*self.arguments)
            if self.handle or not self._npu_error():
                break
        if not self.handle:
            raise RuntimeError(self.dll.lfm3_error().decode(errors="replace"))

    def _npu_error(self):
        return "NPU r" in self.dll.lfm3_error().decode(errors="replace")

    def close(self):
        if self.handle:
            self.dll.lfm3_close(self.handle)
            self.handle = None

    def reset(self):
        self.dll.lfm3_reset(self.handle)
        self.tokens, self.saved, self.reused = [], 0, 0  # what the context holds, the position of `states`, see read()
        self.draft, self.learned = None, 0  # the guess that the NPU has computed, how many of `tokens` the guesses know
        if self.drafts:
            self.drafts.last = None

    def _check(self, failed):
        if failed:
            message = self.dll.lfm3_error().decode(errors="replace")
            self.reset()
            raise RuntimeError(message)

    def _run(self, call, held, again=None):
        """Call the engine. held: the tokens in the context before the call.

        An NPU run can fail or return wrong numbers, which engine/check.h finds. Then open the NPU again,
        read `held` again and repeat the call, or do `again` instead."""
        for attempt in range(3):
            if attempt:
                self.recovered += 1
                self.close()
                self._open()
                call = again or call
                ids = np.asarray(held, np.int32)
                if len(ids) and self.dll.lfm3_prompt(self.handle, ids.ctypes.data, len(ids)) < 0:
                    continue
            result = call()
            if result >= 0:
                return result
            if not self._npu_error():
                break
            self.failure = self.dll.lfm3_error().decode(errors="replace")
        self._check(True)

    def read(self, tokens):
        """Make `tokens` the whole context and return the logits of the last one.

        A beginning that the context already holds is not read again. If the context continues differently,
        it goes back to the end of the previous read(), or to the start."""
        tokens = token_ids(tokens).tolist()
        self._drop()
        same = 0
        while same < min(len(self.tokens), len(tokens) - 1) and self.tokens[same] == tokens[same]:
            same += 1
        if same < len(self.tokens):
            if 0 < self.saved <= same:
                self._run(lambda: self.dll.lfm3_restore(self.handle, self.saved, self.states.ctypes.data), self.tokens)
                del self.tokens[self.saved:]
                self.learned = min(self.learned, self.saved)
                if self.drafts:
                    self.drafts.last = None
            else:
                self.reset()
        self.reused = len(self.tokens)
        logits = self.prompt(tokens[self.reused:])
        self.dll.lfm3_save(self.handle, self.states.ctypes.data)
        self.saved = len(self.tokens)
        return logits

    def prompt(self, tokens):
        """Append all tokens, up to 1,024 at a time, and return the logits of the last one."""
        ids = token_ids(tokens)
        self._drop()
        if self.drafts:
            self.drafts.check(int(ids[0]))
        # Prompts of more than 64 tokens run in a program that rounds its inputs more. The last tokens matter most for
        # the logits, so they run in the program for up to 64 tokens.
        last = ids[-32 if len(ids) > 65 or self.draft_model else -1:].copy()
        ids = ids[:-len(last)]
        self._run(lambda: self.dll.lfm3_prompt(self.handle, ids.ctypes.data, len(ids)), self.tokens)
        self.tokens += ids.tolist()
        if len(last) == 1 and not self.draft_model:
            return self.step(last[0])
        self._run(lambda: self.dll.lfm3_last(self.handle, last.ctypes.data, len(last), self.logits.ctypes.data), self.tokens)
        self.tokens += last.tolist()
        return self.logits

    def step(self, token, want_logits=True):
        """Append a token and return its logits. They stay valid until the next step.

        The NPU computes a guess for the token after it at the same time. If the next call has this token, its logits are
        there already. The guesses change the speed only: the logits are the same bit for bit."""
        token = int(token_ids([token])[0])
        if self.drafts:
            self.drafts.check(token)
        if self.draft == token:
            self.draft = None
            self.tokens.append(token)
            self.accepted += 1
            if want_logits:
                self._run(lambda: self.dll.lfm3_second(self.handle, self.logits.ctypes.data), self.tokens[:-1], lambda: self._raw_step([token], True))
            return self.logits if want_logits else None
        self._drop()
        self.steps += 1
        self.tokens.append(token)
        draft = None
        if self.drafts and want_logits and len(self.tokens) < self.context:
            self.drafts.learn(self.tokens, self.learned)
            self.learned = len(self.tokens)
            draft = self.drafts.guess(self.tokens)
        self._run(lambda: self._raw_step([token] if draft is None else [token, draft], want_logits), self.tokens[:-1])
        self.draft = draft
        return self.logits if want_logits else None

    def follow(self, token, guesses, seen=(), banned=(), temperature=0.0, top_k=50, penalty=1.0, rng=None, parents=None):
        """Append `token` and the guesses that turn out right. Returns the tokens behind `token`: the right guesses and one more, which is
        not in the context yet. At most 31 guesses.

        Every token is drawn from the logits behind the ones before it, as with a step() for each of them.
        seen: the tokens for the repetition penalty. The guesses count as seen from their place on. banned: tokens that must not come
        parents: the guesses branch. parents[i] is the index of the guess before guess i, or -1 for `token`. At most 15 guesses."""
        ids = token_ids([token, *guesses])
        seen, banned = (np.fromiter(v, np.int32) for v in (seen, banned))
        out, numbers = np.empty(len(ids), np.int32), (rng or np.random.default_rng()).random(len(ids))
        self._drop()
        if self.drafts:
            self.drafts.check(int(token))
        rest = seen.ctypes.data, len(seen), banned.ctypes.data, len(banned), top_k, temperature, penalty, numbers.ctypes.data
        if parents is None:
            right = self._run(lambda: self.dll.lfm3_follow(self.handle, ids.ctypes.data, len(ids), out.ctypes.data, *rest), self.tokens)
        else:
            rows = np.array([-1, *(p + 1 for p in parents)], np.int32)
            if len(rows) != len(ids):
                raise ValueError("expected one parent for each guess")
            right = self._run(lambda: self.dll.lfm3_follow_tree(self.handle, ids.ctypes.data, rows.ctypes.data, len(ids), out.ctypes.data, *rest), self.tokens)
        self.steps += 1
        self.tokens += [int(token), *out[:right].tolist()]
        return out[:right + 1].tolist()

    def guesses(self, token, most=15, banned=()):
        """Guesses of the draft model behind `token`, which is not in the context yet: (tokens, parents) for follow().

        There are none at the end of the context, or while the context holds a token from step(): only read() and follow() compute
        what the draft model needs."""
        ids, parents = np.empty(15, np.int32), np.empty(15, np.int32)
        banned = np.fromiter(banned, np.int32)
        count = self._run(lambda: self.dll.lfm3_draft(self.handle, int(token), most, ids.ctypes.data, parents.ctypes.data, banned.ctypes.data, len(banned)), self.tokens)
        return ids[:count].tolist(), parents[:count].tolist()

    def _raw_step(self, tokens, want_logits):
        ids = np.asarray(tokens, np.int32)
        return self.dll.lfm3_step(self.handle, ids.ctypes.data, len(ids), self.logits.ctypes.data if want_logits else None)

    def _drop(self):
        """Forget the guess in the context."""
        if self.draft is not None:
            self.draft = None
            self._check(self.dll.lfm3_back(self.handle))

    def times(self):
        out = np.zeros(3)
        self.dll.lfm3_times(self.handle, out.ctypes.data)
        return dict(zip(("total", "npu", "attention"), out.tolist()))

    def self_test(self):
        out = np.zeros(len(TESTS))
        self.dll.lfm3_test(self.handle, out.ctypes.data)
        return dict(zip(TESTS, out.tolist()))
