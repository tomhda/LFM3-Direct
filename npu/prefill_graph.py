"""Prompt processing for 128 tokens on 32 cores (prefill.cc): 16 pairs, two per column. A pair has one input stream and one result stream.

The cores, the memory tiles and their connections are those of prompt_graph.py. A run is one step of a layer for one chunk of 128 tokens or
for two of them, one after the other. The instruction streams of the steps share one xclbin:
    product CHUNKS PASSES      the products with 2,048 columns and PASSES * 1,024 rows
    attention CHUNKS KEYS...   the attention and the output projection. KEYS: pieces of 32 keys for each chunk
    feed_forward CHUNKS        the feed-forward block
Arguments of a run: A weights [pair][pass][512 columns][4 pieces], B plans and x, C keys and values [4 heads][32 keys][2 pieces], D results.
The host writes the lengths and the distance of the heads in C into the instruction stream (prefill.h): KEYS and STRIDE only mark the places."""
import sys
import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *

kind, chunks, *shape = sys.argv[1], *map(int, sys.argv[2:])
i32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
f32 = lambda n: np.ndarray[(n,), np.dtype[np.float32]]
IN, OUT, DMA = DMAChannelDir.S2MM, DMAChannelDir.MM2S, WireBundle.DMA
PAIRS, JOIN = 16, 4
PIECE, PART, RESULT = 1152, 288, 576  # words, as in layout.h: weights or x of 256 columns, x of 32 columns and 32 tokens, a buffer of results
HALF = PART // 2                     # x of 32 columns and 16 tokens
DEPTH = 2                            # buffers in the memory tiles
STRIDE = 113                         # 32 keys each. No other offset in these streams is a multiple of this distance: prefill.h searches for it
STACK = 0x800


def place(*banks):
    """Every list of buffers starts at the given address."""
    out = {}
    for start, limit, items in banks:
        at = start
        for name, words in items:
            out[name] = (at, words)
            at += words * 4
        assert at <= limit, (hex(at), items)
    return out


# x, the sums and the weights are in different 16 KB banks. e: expanded weights; the lower core holds the input stream, the upper one the results.
small = lambda k: [(f"table{k}", 48), (f"steps{k}", 16)] + [(f"x{k}{i}", PIECE) for i in range(3)]
FIRST = place((STACK, 0x4000, small(0)), (0x4000, 0x8000, [("sum0", 4096)]), (0x8000, 0x10000, [("e0", 2304)] + [(f"w{i}", PIECE) for i in range(5)]))
SECOND = place((STACK, 0x4000, small(1)), (0x4000, 0x8000, [("sum1", 4096)]), (0x8000, 0x10000, [("e1", 2304)] +
               [(n, PART) for n in ("y00", "y01", "y10", "y11")] + [(f"r{k}{i}", RESULT) for i in range(4) for k in range(2)]))
ORDER = "w0 w1 w2 w3 w4 x{0}0 x{0}1 x{0}2 r{0}0 r{0}1 r{0}2 r{0}3 y{0}0 y{0}1 sum{0} table{0} steps{0} e0 e1"
is_float = lambda name: name.startswith("sum")
# Locks of a tile, as in prefill.cc
W_FREE, W_DONE, W_FULL, W_SECOND, X_FREE, X_FULL = range(6)                                       # first core. W_DONE: it has used the buffer
R_FREE0, R_FULL0, R_FREE1, R_FULL1, _, _, Y_FREE0, Y_FULL0, Y_FREE1, Y_FULL1 = range(10)          # second core

with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def design():
        shims = [tile(i, 0) for i in range(8)]
        joins, hubs = [tile(2 * g, 1) for g in range(PAIRS // JOIN)], [tile(3, 1), tile(5, 1)]
        pairs = [[tile(n // 2, 2 + n % 2 * 2 + k) for k in range(2)] for n in range(PAIRS)]
        typed = lambda name, words: (f32 if is_float(name) else i32)(words)
        words = {k: n for k, (_, n) in {**FIRST, **SECOND}.items()}
        run = external_func("run", inputs=[typed(k, words[k]) for k in ORDER.format(0).split()] + [np.int32], link_with="prefill.o")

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
                        dma_bd(memory, *(zip(*dimensions) if dimensions else ()), offset=offset, transfer_len=size)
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
            """The parts of all pairs. A core receives 256 columns of 16 tokens, 4 times for its 64 tokens, then the next 256 columns."""
            memory = [[buffer(t, i32(PART * JOIN), name=f"hub{k}_{g}_{b}") for b in range(DEPTH)] for g in range(PAIRS // JOIN)]
            locks = pool(t, f"hub{k}", PAIRS // JOIN)
            half = HALF * JOIN
            order = [(JOIN, HALF), (2, half), (HALF, 1)]  # [pair][tokens] -> [tokens][pair]

            @memtile_dma(t)
            def dma(bd):
                channels(bd, [(IN, g, [(m, 0, PART * JOIN, order, *locks[g]) for m in memory[g]]) for g in range(PAIRS // JOIN)] +
                         [(OUT, 0, [(memory[g][b], i * half, half, None, locks[g][1] if i == 0 else None, locks[g][0] if i else None)
                                    for c in (0, 2) for b in range(DEPTH) for i in range(2) for g in (c, c + 1)])])

        for g, t in enumerate(joins):
            join(g, t)
            for k in range(2):
                flow(t, DMA, k, hubs[k], DMA, g)
        for k, t in enumerate(hubs):
            hub(k, t)

        def program(n, first, second):
            data = {k: buffer(t, typed(k, size), name=f"{k}_{n}", address=at) for t, table in ((first, FIRST), (second, SECOND)) for k, (at, size) in table.items()}
            name = lambda t, i, init: lock(t, lock_id=i, init=init, sym_name=f"lock{n}_{0 if t is first else 1}_{i}")
            a = [name(first, i, init) for i, init in enumerate((5, 0, 0, 0, 3, 0, 1, 0))]                      # 6, 7: e0 free, full
            b = [name(second, i, init) for i, init in enumerate((4, 0, 4, 0, 3, 0, 2, 0, 2, 0, 0, 0, 1, 0))]  # 12, 13: e1 free, full
            x = lambda k, locks: (IN, 1, [(data[f"x{k}{i}"], 0, PIECE, None, locks[X_FREE], locks[X_FULL]) for i in range(3)])

            @mem(first)
            def dma(bd):
                channels(bd, [(IN, 0, [(data[f"w{i}"], 0, PIECE, None, a[W_FREE], a[W_FULL]) for i in range(5)]), x(0, a)])

            @mem(second)
            def dma(bd):
                channels(bd, [x(1, b), (OUT, 0, [(data[f"r{k}{i}"], 0, RESULT, None, b[2 * k + 1], b[2 * k]) for i in range(4) for k in range(2)]),
                              (OUT, 1, [(data[f"y{k}{i}"], 0, PART, None, b[Y_FULL0 + 2 * k], b[Y_FREE0 + 2 * k]) for i in range(2) for k in range(2)])])

            shim, side = shims[n // 2], n % 2
            flow(shim, DMA, side, first, DMA, 0)
            flow(second, DMA, 0, shim, DMA, side)
            flow(second, DMA, 1, joins[n // JOIN], DMA, n % JOIN)
            flow(hubs[0], DMA, 0, first, DMA, 1)
            flow(hubs[1], DMA, 0, second, DMA, 1)
            for symbol, direction in (f"w{n}", OUT), (f"r{n}", IN):
                shim_dma_allocation(symbol, shim, direction, side)

            for k, t in enumerate((first, second)):
                @core(t, stack_size=STACK)
                def body():
                    run(*[data[name] for name in ORDER.format(k).split()], k)

        for n, (first, second) in enumerate(pairs):
            program(n, first, second)

        big = i32(1 << 28)

        @runtime_sequence(big, big, big, big)
        def sequence(A, B, C, D):
            def task(name, buffer, offset, sizes, strides, step=None, repeat=1, token=False):
                return tasks(name, [(buffer, offset, sizes, strides, step)], repeat, token)

            def tasks(name, blocks, repeat=1, token=False):
                """blocks: (buffer, offset, sizes, strides, iteration) one after the other, all of them `repeat` times. Not started."""
                t = dma_configure_task_for(name, repeat_count=repeat - 1, issue_token=token)
                with bds(t) as bd:
                    for i, (buffer, offset, sizes, strides, step) in enumerate(blocks):
                        with bd[i]:
                            shim_dma_bd(buffer, offset=offset, sizes=sizes, strides=strides, iteration=step)
                            next_bd(bd[i + 1]) if i + 1 < len(blocks) else EndOp()
                return t

            line = lambda buffer, offset, words, step=None: (buffer, offset, [1, 1, words], [0, 0, 1], step)
            start = lambda *lists: [dma_start_task(t) for tasks in lists for t in tasks]
            wait = lambda tasks: [dma_await_task(t) for t in tasks]
            free = lambda tasks: [dma_free_task(t) for t in tasks]

            def inputs(plans, pieces, passes, blocks, weights):
                """The plan and x piece 0, then for each block the next x piece (at the end piece 0 again) and its weights."""
                n, out = passes * blocks, []
                for i in range(PAIRS):
                    at = plans[1] + i * pieces * PIECE
                    out.append(tasks(f"w{i}", [line(plans[0], at, 2 * PIECE)]))
                    out.append(tasks(f"w{i}", [line(plans[0], at + PIECE, PIECE, BdIteration(blocks, PIECE, 1)),
                                               line(A, weights + i * n * 4 * PIECE, 4 * PIECE, BdIteration(n, 4 * PIECE))], n))
                return out

            def product(passes, blocks, weights, plans, results):
                """plans: (buffer, offset) of [pair][plan, x pieces]. Returns the input and the output tasks."""
                size = passes * 8 * RESULT
                received = [tasks(f"r{i}", [line(D, results + i * size, size)], token=True) for i in range(PAIRS)]
                return inputs(plans, 1 + blocks, passes, blocks, weights), received

            # The second product of a step starts with a plan that the host has written to D. Everything is ready before the first one ends.
            # A shim tile has 16 descriptors: those of a finished part are used again.
            if kind == "product":                                  # B: [chunk][pair][plan, x]. D: [chunk][pair] results
                passes, = shape
                every = [product(passes, 4, 0, (B, c * PAIRS * 5 * PIECE), c * PAIRS * passes * 8 * RESULT) for c in range(chunks)]
                for sent, received in every:
                    start(received, sent)
                for sent, received in every:
                    wait(received)
            elif kind == "feed_forward":                           # B: [chunk][pair][plan, x]. D: [chunk]{[pair][plan, x], [pair] results}
                size = PAIRS * (16 * PIECE + 16 * RESULT)

                def gates(c):
                    received = [tasks(f"r{i}", [line(D, c * size + (i * 16 + 1) * PIECE, 15 * PIECE)], token=True) for i in range(PAIRS)]
                    sent = inputs((B, c * PAIRS * 5 * PIECE), 5, 15, 4, 0)
                    start(received, sent)
                    return sent, received

                sent, received = gates(0)
                for c in range(chunks):
                    down, rows = product(2, 15, PAIRS * 60 * 4 * PIECE, (D, c * size), c * size + PAIRS * 16 * PIECE)
                    start(rows)
                    wait(received)
                    start(down)
                    if c + 1 < chunks:
                        free(sent)
                        sent, received = gates(c + 1)
                    wait(rows)
                    if c + 1 < chunks:
                        free(down)
            else:                                                  # B: [chunk][pair][plan, 2 x (gates, queries)]. D: [chunk]{[pair][plan, x], [pair] results}
                size, before = PAIRS * (5 * PIECE + 16 * RESULT), None

                def heads(c):
                    received = [task(f"r{i}", D, c * size + (i * 5 + 1) * PIECE + p * 2 * PART, [2, 2, PART], [PART, 4 * PART, 1], BdIteration(2, 8 * PART), 2, True)
                                for i in range(PAIRS) for p in range(2)]
                    start(received)
                    return received

                for c in range(chunks):
                    sent = []
                    for i in range(PAIRS):
                        at = (c * PAIRS + i) * 7 * PIECE
                        sent.append(tasks(f"w{i}", [line(B, at, PIECE)]))
                        keys = line(C, i // 4 * STRIDE * 2 * PIECE, shape[c] * 2 * PIECE)
                        sent.append(tasks(f"w{i}", [line(B, at + PIECE, 3 * PIECE, BdIteration(2, 3 * PIECE)), keys], 2))
                    if before:
                        start(sent)
                        wait(before[1])
                        free(before[0])
                    received = heads(c)
                    if not before:
                        start(sent)
                    wait(received)
                    free(sent)
                    before = product(2, 4, 0, (D, c * size), c * size + PAIRS * 5 * PIECE)
                    start(before[1], before[0])
                wait(before[1])

    print(ctx.module)
