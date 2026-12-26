"""Prompt processing on 32 cores: 16 pairs, two per column. A pair has one weight stream and one result stream.

The lower core of a pair (`first`) computes tokens 0 to 15 and holds the weight buffers; the upper core (`second`) computes tokens
16 to 31 and holds the buffers of both cores for the results and for the parts of x. Each core reads and writes the memory of the other.
Each core holds the x values of its own rows. Four memory tiles join the parts of four pairs, and two more collect the parts of all pairs,
one for each half of the tokens, and send every core the x values it needs. The control flow of the cores is in prompt.cc (run)."""
import sys
import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.dialects import memref
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.ir import IntegerType, MemRefType, TypeAttr

pieces, results = map(int, sys.argv[1:3])  # pieces sent per pair, result groups per core
i32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
f32 = lambda n: np.ndarray[(n,), np.dtype[np.float32]]
IN, OUT, DMA = DMAChannelDir.S2MM, DMAChannelDir.MM2S, WireBundle.DMA
PAIRS, JOIN = 16, 4
PIECE, PART, GROUP = 1152, 288, 512  # words, as in layout.h: weights or x of 256 columns, x of 32 rows, 32 rows of 16 tokens
HALF = PART // 2                     # x of 32 rows and 8 tokens
DEPTH = 2                            # buffers in the memory tiles
# address and words of every buffer. x, the weights and the results are in different 16 KB banks.
FIRST = dict(own0=(0xA00, 6 * GROUP), extra0=(0x3A00, PART), constant0=(0x3E80, 32), steps0=(0x3F00, 16),
             x00=(0x4000, PIECE), x01=(0x5200, PIECE), x02=(0x6400, PIECE), norm0=(0x7600, 128),
             w0=(0x8000, PIECE), w1=(0x9200, PIECE), w2=(0xA400, PIECE), w3=(0xB600, PIECE), w4=(0xC800, PIECE), h0=(0xDA00, 4 * GROUP))
SECOND = dict(own1=(0xA00, 6 * GROUP), extra1=(0x3A00, PART), constant1=(0x3E80, 32), steps1=(0x3F00, 16),
              x10=(0x4000, PIECE), x11=(0x5200, PIECE), x12=(0x6400, PIECE), norm1=(0x7600, 128), hand=(0x7800, 192),
              h1=(0x8000, 4 * GROUP), narrow1=(0xA000, 4 * PART), narrow0=(0xB200, 4 * PART),
              y00=(0xC400, PART), y01=(0xC880, PART), y10=(0xCD00, PART), y11=(0xD180, PART), r0=(0xD600, GROUP), r1=(0xDE00, GROUP))
ORDER = "w0 w1 w2 w3 w4 x{0}0 x{0}1 x{0}2 r{0} y{0}0 y{0}1 hand h{0} own{0} narrow{0} extra{0} norm{0} constant{0} steps{0}"
is_float = lambda name: name.rstrip("01") in ("h", "own", "norm")
# Locks of a tile, as in prompt.cc
W_FREE, W_DONE, W_FULL, W_SECOND, X_FREE, X_FULL = range(6)                                       # first core. W_DONE: it has used the weights
R_FREE0, R_FULL0, R_FREE1, R_FULL1, _, _, Y_FREE0, Y_FULL0, Y_FREE1, Y_FULL1, HAND_FREE, HAND_FULL = range(12)  # second core

with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def design():
        shims = [tile(i, 0) for i in range(8)]
        joins, hubs = [tile(2 * g, 1) for g in range(PAIRS // JOIN)], [tile(3, 1), tile(5, 1)]
        pairs = [[tile(n // 2, 2 + n % 2 * 2 + k) for k in range(2)] for n in range(PAIRS)]
        typed = lambda name, words: (f32 if is_float(name) else i32)(words)
        words = {k: n for k, (_, n) in {**FIRST, **SECOND}.items()}
        run = external_func("run", inputs=[typed(k, words[k]) for k in ORDER.format(0).split()] + [np.int32])

        def channels(bd, rings):
            """rings: (direction, channel, blocks). blocks: an endless ring of (buffer, offset, words, dimensions, acquire, release);
            acquire: a lock, or None. release: a lock, or None."""
            count, at = len(rings), len(rings) + 1
            for i, (direction, channel, blocks) in enumerate(rings):
                with bd[i]:
                    dma_start(direction, channel, dest=bd[at], chain=bd[i + 1])
                for j, (memory, offset, size, dimensions, take, give) in enumerate(blocks):
                    with bd[at + j]:
                        # A block has to name both locks: without `take` the acquire is disabled, without `give` the lock stays as it is.
                        use_lock(take or give, LockAction.AcquireGreaterEqual, value=1, **({} if take else dict(acq_en=False)))
                        dma_bd(memory, offset=offset, len=size, **(dict(dimensions=dimensions) if dimensions else {}))
                        use_lock(give or take, LockAction.Release, value=1 if give else 0)
                        next_bd(bd[at + (j + 1) % len(blocks)])
                at += len(blocks)
            with bd[count]:
                EndOp()

        def pool(t, name, count):
            """`count` pairs of locks: free, full."""
            return [(lock(t, lock_id=2 * k, init=DEPTH, sym_name=f"{name}_free{k}"), lock(t, lock_id=2 * k + 1, init=0, sym_name=f"{name}_full{k}"))
                    for k in range(count)]

        def join(g, t):
            """The parts of four pairs, for the first cores and for the second cores."""
            memory = [[buffer(t, i32(PART * JOIN), name=f"join{g}_{k}_{b}") for b in range(DEPTH)] for k in range(2)]
            locks = [pool_locks[k::2] for pool_locks in [pool(t, f"join{g}", 2 * JOIN)] for k in range(2)]

            @memtile_dma(t)
            def dma(bd):
                channels(bd, [(IN, p, [(memory[k][b], p * PART, PART, None, *locks[k][p]) for b in range(DEPTH) for k in range(2)]) for p in range(JOIN)] +
                         [(OUT, k, [(memory[k][b], p * PART, PART, None, *locks[k][p][::-1]) for b in range(DEPTH) for p in range(JOIN)]) for k in range(2)])

        def hub(k, t):
            """The parts of all pairs. A core receives 256 columns of 8 tokens, then the same columns of the other 8 tokens."""
            memory = [[buffer(t, i32(PART * JOIN), name=f"hub{k}_{g}_{b}") for b in range(DEPTH)] for g in range(PAIRS // JOIN)]
            locks = pool(t, f"hub{k}", PAIRS // JOIN)
            half = HALF * JOIN
            order = [(JOIN, HALF), (2, half), (HALF, 1)]  # [pair][tokens] -> [tokens][pair]

            @memtile_dma(t)
            def dma(bd):
                channels(bd, [(IN, g, [(m, 0, PART * JOIN, order, *locks[g]) for m in memory[g]]) for g in range(PAIRS // JOIN)] +
                         [(OUT, 0, [(memory[g][b], i * half, half, None, locks[g][1] if i == 0 else None, locks[g][0] if i else None)
                                    for b in range(DEPTH) for c in (0, 2) for i in range(2) for g in (c, c + 1)])])

        for g, t in enumerate(joins):
            join(g, t)
            for k in range(2):
                flow(t, DMA, k, hubs[k], DMA, g)
        for k, t in enumerate(hubs):
            hub(k, t)

        def program(n, first, second):
            data = {k: buffer(t, typed(k, size), name=f"{k}_{n}", address=at) for t, table in ((first, FIRST), (second, SECOND)) for k, (at, size) in table.items()}
            name = lambda t, i, init: lock(t, lock_id=i, init=init, sym_name=f"lock{n}_{0 if t is first else 1}_{i}")
            a = [name(first, i, init) for i, init in enumerate((5, 0, 0, 0, 3, 0))]
            b = [name(second, i, init) for i, init in enumerate((1, 0, 1, 0, 3, 0, 2, 0, 2, 0, 1, 0))]
            x = lambda k, locks: (IN, 1, [(data[f"x{k}{i}"], 0, PIECE, None, locks[X_FREE], locks[X_FULL]) for i in range(3)])

            @mem(first)
            def dma(bd):
                channels(bd, [(IN, 0, [(data[f"w{i}"], 0, PIECE, None, a[W_FREE], a[W_FULL]) for i in range(5)]), x(0, a)])

            @mem(second)
            def dma(bd):
                channels(bd, [x(1, b), (OUT, 0, [(data[f"r{k}"], 0, GROUP, None, b[2 * k + 1], b[2 * k]) for k in range(2)]),
                              (OUT, 1, [(data[f"y{k}{i}"], 0, PART, None, b[Y_FULL0 + 2 * k], b[Y_FREE0 + 2 * k]) for i in range(2) for k in range(2)])])

            shim, side = shims[n // 2], n % 2
            flow(shim, DMA, side, first, DMA, 0)
            flow(second, DMA, 0, shim, DMA, side)
            flow(second, DMA, 1, joins[n // JOIN], DMA, n % JOIN)
            flow(hubs[0], DMA, 0, first, DMA, 1)
            flow(hubs[1], DMA, 0, second, DMA, 1)
            for symbol, direction in (f"w{n}", OUT), (f"r{n}", IN):  # the allocation refers to a symbol of the same name
                memref.global_(symbol, TypeAttr.get(MemRefType.get([1], IntegerType.get_signless(32))), sym_visibility="public")
                shim_dma_allocation(symbol, direction, side, n // 2)

            for k, t in enumerate((first, second)):
                @core(t, "prompt.o", stack_size=0xA00)
                def body():
                    run(*[data[name] for name in ORDER.format(k).split()], k)

        for n, (first, second) in enumerate(pairs):
            program(n, first, second)

        @runtime_sequence(i32(pieces * PIECE * PAIRS), f32(results * GROUP * 2 * PAIRS))
        def sequence(A, D):
            size = 2 * results * GROUP
            for i in range(PAIRS):
                npu_dma_memcpy_nd(f"r{i}", 2 + i % 2, D, offsets=[0, 0, 0, i * size], sizes=[1, 1, 1, size], issue_token=True)
            for i in range(PAIRS):
                npu_dma_memcpy_nd(f"w{i}", i % 2, A, offsets=[0, 0, 0, i * pieces * PIECE], sizes=[1, 1, 1, pieces * PIECE])
            dma_wait(*[f"r{i}" for i in range(PAIRS)])

    print(ctx.module)
