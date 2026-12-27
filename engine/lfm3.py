"""Python binding for build/engine.dll."""
import ctypes as c
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("conv_in", "conv_out", "ffn", "attn_in", "head", "prompt")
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


class Engine:
    """One conversation. Use it from one thread at a time."""

    # Idle OpenMP threads must sleep: spinning slows the NPU runs.
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")

    def __init__(self, model=ROOT / "local/model.gguf", context=4096, threads=4, drafts=True):
        try:
            d = self.dll = c.CDLL(str(ROOT / "build/engine.dll"))
        except OSError as e:
            raise RuntimeError("cannot load engine.dll. It needs the NPU driver and the Microsoft Visual C++ Redistributable (x64)") from e
        if not hasattr(d, "lfm3_second"):
            raise RuntimeError("the files in build/ belong to another version: python build.py")
        d.lfm3_error.restype = c.c_char_p
        d.lfm3_open.restype = c.c_void_p
        d.lfm3_open.argtypes = [c.c_char_p, c.c_char_p, c.c_int, c.c_int]
        d.lfm3_step.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p]
        d.lfm3_prompt.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
        d.lfm3_restore.argtypes = [c.c_void_p, c.c_int, c.c_void_p]
        d.lfm3_reset.argtypes = d.lfm3_close.argtypes = d.lfm3_back.argtypes = [c.c_void_p]
        d.lfm3_times.argtypes = d.lfm3_test.argtypes = d.lfm3_save.argtypes = d.lfm3_second.argtypes = [c.c_void_p, c.c_void_p]
        self.handle = d.lfm3_open(str(model).encode(), str(ROOT / "build").encode(), context, threads)
        if not self.handle:
            raise RuntimeError(d.lfm3_error().decode(errors="replace"))
        self.logits = np.empty(VOCAB, np.float32)
        self.states = np.empty(d.lfm3_saved_floats(), np.float32)
        self.context, self.drafts = context, Drafts() if drafts else None
        self.steps = self.accepted = 0  # runs of step(), and how often it had the logits already
        self.reset()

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
                self._check(self.dll.lfm3_restore(self.handle, self.saved, self.states.ctypes.data))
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
        """Append all tokens, 32 at a time, and return the logits of the last one."""
        ids = token_ids(tokens)
        self._drop()
        if self.drafts:
            self.drafts.check(int(ids[0]))
        self._check(self.dll.lfm3_prompt(self.handle, ids.ctypes.data, len(ids) - 1))
        self.tokens += ids[:-1].tolist()
        return self.step(ids[-1])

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
                self._check(self.dll.lfm3_second(self.handle, self.logits.ctypes.data))
            return self.logits if want_logits else None
        self._drop()
        self.steps += 1
        self.tokens.append(token)
        draft = None
        if self.drafts and want_logits and len(self.tokens) < self.context:
            self.drafts.learn(self.tokens, self.learned)
            self.learned = len(self.tokens)
            draft = self.drafts.guess(self.tokens)
        self._step([token] if draft is None else [token, draft], want_logits)
        self.draft = draft
        return self.logits if want_logits else None

    def _step(self, tokens, want_logits=True):
        ids = np.asarray(tokens, np.int32)
        self._check(self.dll.lfm3_step(self.handle, ids.ctypes.data, len(ids), self.logits.ctypes.data if want_logits else None))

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
