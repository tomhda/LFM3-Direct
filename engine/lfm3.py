"""Python binding for build/engine.dll."""
import ctypes as c
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("conv_in", "conv_out", "ffn", "attn_in", "head", "prompt")
VOCAB = 128000


class Engine:
    # Idle OpenMP threads must sleep: spinning slows the NPU runs.
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")

    def __init__(self, model=ROOT / "local/model.gguf", context=4096, threads=4):
        try:
            d = self.dll = c.CDLL(str(ROOT / "build/engine.dll"))
        except OSError as e:
            raise RuntimeError("cannot load engine.dll. It needs the NPU driver and the Microsoft Visual C++ Redistributable (x64)") from e
        d.lfm3_error.restype = c.c_char_p
        d.lfm3_open.restype = c.c_void_p
        d.lfm3_open.argtypes = [c.c_char_p, c.c_char_p, c.c_int, c.c_int]
        d.lfm3_step.argtypes = [c.c_void_p, c.c_int, c.c_void_p]
        d.lfm3_prompt.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
        d.lfm3_restore.argtypes = [c.c_void_p, c.c_int, c.c_void_p]
        d.lfm3_reset.argtypes = d.lfm3_close.argtypes = [c.c_void_p]
        d.lfm3_times.argtypes = d.lfm3_test.argtypes = d.lfm3_save.argtypes = [c.c_void_p, c.c_void_p]
        self.handle = d.lfm3_open(str(model).encode(), str(ROOT / "build").encode(), context, threads)
        if not self.handle:
            raise RuntimeError(d.lfm3_error().decode(errors="replace"))
        self.logits = np.empty(VOCAB, np.float32)
        self.states = np.empty(d.lfm3_saved_floats(), np.float32)
        self.reset()

    def close(self):
        if self.handle:
            self.dll.lfm3_close(self.handle)
            self.handle = None

    def reset(self):
        self.dll.lfm3_reset(self.handle)
        self.tokens, self.saved, self.reused = [], 0, 0  # what the context holds, the position of `states`, see read()

    def _check(self, failed):
        if failed:
            message = self.dll.lfm3_error().decode(errors="replace")
            self.reset()
            raise RuntimeError(message)

    def read(self, tokens):
        """Make `tokens` the whole context and return the logits of the last one.

        A beginning that the context already holds is not read again. If the context continues differently,
        it goes back to the end of the previous read(), or to the start."""
        same = 0
        while same < min(len(self.tokens), len(tokens) - 1) and self.tokens[same] == tokens[same]:
            same += 1
        if same < len(self.tokens):
            if self.saved <= same:
                self._check(self.dll.lfm3_restore(self.handle, self.saved, self.states.ctypes.data))
                del self.tokens[self.saved:]
            else:
                self.reset()
        self.reused = len(self.tokens)
        logits = self.prompt(tokens[self.reused:])
        self.dll.lfm3_save(self.handle, self.states.ctypes.data)
        self.saved = len(self.tokens)
        return logits

    def prompt(self, tokens):
        """Append all tokens, 32 at a time, and return the logits of the last one."""
        ids = np.asarray(tokens, np.int32)
        self._check(self.dll.lfm3_prompt(self.handle, ids.ctypes.data, len(ids) - 1))
        self.tokens += ids[:-1].tolist()
        return self.step(ids[-1])

    def step(self, token, want_logits=True):
        self._check(self.dll.lfm3_step(self.handle, int(token), self.logits.ctypes.data if want_logits else None))
        self.tokens.append(int(token))
        return self.logits if want_logits else None

    def times(self):
        out = np.zeros(3)
        self.dll.lfm3_times(self.handle, out.ctypes.data)
        return dict(zip(("total", "npu", "attention"), out.tolist()))

    def self_test(self):
        out = np.zeros(len(TESTS))
        self.dll.lfm3_test(self.handle, out.ctypes.data)
        return dict(zip(TESTS, out.tolist()))
