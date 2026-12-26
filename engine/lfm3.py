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
        d = self.dll = c.CDLL(str(ROOT / "build/engine.dll"))
        d.lfm3_error.restype = c.c_char_p
        d.lfm3_open.restype = c.c_void_p
        d.lfm3_open.argtypes = [c.c_char_p, c.c_char_p, c.c_int, c.c_int]
        d.lfm3_step.argtypes = [c.c_void_p, c.c_int, c.c_void_p]
        d.lfm3_prompt.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
        d.lfm3_reset.argtypes = d.lfm3_close.argtypes = [c.c_void_p]
        d.lfm3_times.argtypes = d.lfm3_test.argtypes = [c.c_void_p, c.c_void_p]
        self.handle = d.lfm3_open(str(model).encode(), str(ROOT / "build").encode(), context, threads)
        if not self.handle:
            raise RuntimeError(d.lfm3_error().decode(errors="replace"))
        self.logits = np.empty(VOCAB, np.float32)

    def close(self):
        if self.handle:
            self.dll.lfm3_close(self.handle)
            self.handle = None

    def reset(self):
        self.dll.lfm3_reset(self.handle)

    def prompt(self, tokens):
        """Read all tokens, 32 at a time, and return the logits of the last one."""
        ids = np.asarray(tokens, np.int32)
        if self.dll.lfm3_prompt(self.handle, ids.ctypes.data, len(ids) - 1):
            raise RuntimeError(self.dll.lfm3_error().decode(errors="replace"))
        return self.step(ids[-1])

    def step(self, token, want_logits=True):
        if self.dll.lfm3_step(self.handle, int(token), self.logits.ctypes.data if want_logits else None):
            raise RuntimeError(self.dll.lfm3_error().decode(errors="replace"))
        return self.logits if want_logits else None

    def times(self):
        out = np.zeros(3)
        self.dll.lfm3_times(self.handle, out.ctypes.data)
        return dict(zip(("total", "npu", "attention"), out.tolist()))

    def self_test(self):
        out = np.zeros(len(TESTS))
        self.dll.lfm3_test(self.handle, out.ctypes.data)
        return dict(zip(TESTS, out.tolist()))
