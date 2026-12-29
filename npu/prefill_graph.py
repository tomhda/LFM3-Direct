"""Prompt processing for 128 tokens on 32 cores (prefill.cc): 8 columns of two pairs. A run is one step of a layer for one chunk of 128 tokens or two.

A column has one stream of weights, which goes to both pairs. With two chunks, each pair computes one of them with the same weights. With one
chunk, each pair takes its own half of the stream. x is broadcast from the memory tiles, which keep it for all passes of a step: for the pairs
of a chunk, sets 0 to 2 (of 16 tokens) of the first cores, those of the second cores, and set 3 of both. The instruction streams share one xclbin:
    product CHUNKS PASSES      the products with 2,048 columns and PASSES * 1,024 rows
    attention CHUNKS KEYS...   the attention and the output projection. KEYS: pieces of 32 keys for each chunk
    feed_forward CHUNKS        the feed-forward block
Arguments of a run: A weights [16][pass][512 columns][4 pieces], B plans and x, C keys and values [4 heads][32 keys][2 pieces], D results.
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
COLUMNS, PAIRS = 8, 16
PIECE, PART, RESULT = 1152, 288, 576  # words, as in layout.h: weights or x of 256 columns, x of 32 columns and 32 tokens, a buffer of results
HALF = PART // 2                     # x of 32 columns and 16 tokens
STRIDE = 131                         # 32 keys each. No other offset in these streams is a multiple of this distance: prefill.h searches for it
STACK = 0x800
HUBS = 1, 2, 3, 4, 5, 6              # columns of the memory tiles for x: [chunk][first cores, second cores, set 3 of both]
SETS = 3, 3, 2
BLOCKS = 15                          # of 512 columns that a memory tile keeps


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


# A core does not lose cycles as long as x, the sums and the weights that it reads are in different 16 KB banks, and the other core and the DMA use others.
# e: expanded weights; the lower core holds the input stream, the upper one the results.
small = lambda k: [(f"table{k}", 48), (f"steps{k}", 16)] + [(f"x{k}{i}", PIECE) for i in range(3)]
FIRST = place((STACK, 0x4000, small(0)), (0x4000, 0x8000, [("sum0", 4096)]), (0x8000, 0xC000, [("e0", 2304)]), (0xC000, 0x10000, [(f"w{i}", PIECE) for i in range(3)]))
SECOND = place((STACK, 0x4000, small(1)), (0x4000, 0x8000, [("sum1", 4096)]), (0x8000, 0xC000, [("e1", 2304)] + [(f"r0{i}", RESULT) for i in range(3)]),
               (0xC000, 0x10000, [("c0", PIECE), ("c1", PIECE)] + [(f"r1{i}", RESULT) for i in range(3)]))
ORDER = "w0 w1 w2 x{0}0 x{0}1 x{0}2 c{0} r{0}0 r{0}1 r{0}2 sum{0} table{0} steps{0} e0 e1"
is_float = lambda name: name.startswith("sum")
# Locks of a tile, as in prefill.cc
W_FREE, W_DONE, W_FULL, W_SECOND, X_FREE, X_FULL = range(6)                                       # first core. W_DONE: it has used the buffer
R_FREE0, R_FULL0, R_FREE1, R_FULL1, _, _, C_FREE0, C_FULL0, C_FREE1, C_FULL1 = range(10)          # second core

with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def design():
        shims = [tile(i, 0) for i in range(COLUMNS)]
        hubs = [tile(c, 1) for c in HUBS]
        pairs = [[tile(n // 2, 2 + n % 2 * 2 + k) for k in range(2)] for n in range(PAIRS)]
        typed = lambda name, words: (f32 if is_float(name) else i32)(words)
        words = {k: n for k, (_, n) in {**FIRST, **SECOND}.items()}
        run = external_func("run", inputs=[typed(k, words[k]) for k in ORDER.format(0).split()] + [np.int32], link_with="prefill.o")

        def channels(bd, rings):
            """rings: (direction, channel, blocks). blocks: an endless ring of (buffer, acquire, release). The buffers of 1,152 words that arrive
            on the channels of x get the order [32 of 8 columns][2 of 8 tokens][72 bytes]; the stream has the first 8 tokens before the last 8."""
            count, at = len(rings), len(rings) + 1
            for i, (direction, channel, blocks, *order) in enumerate(rings):
                with bd[i]:
                    dma_start(direction, channel, dest=bd[at], chain=bd[i + 1])
                for j, (memory, size, take, give) in enumerate(blocks):
                    with bd[at + j]:
                        use_lock(take, LockAction.AcquireGreaterEqual)
                        dma_bd(memory, offset=0, transfer_len=size, **(order[0] if order else {}))
                        use_lock(give, LockAction.Release)
                        next_bd(bd[at + (j + 1) % len(blocks)])
                at += len(blocks)
            with bd[count]:
                EndOp()

        def program(n, first, second):
            data = {k: buffer(t, typed(k, size), name=f"{k}_{n}", address=at) for t, table in ((first, FIRST), (second, SECOND)) for k, (at, size) in table.items()}
            name = lambda t, i, init: lock(t, lock_id=i, init=init, sym_name=f"lock{n}_{0 if t is first else 1}_{i}")
            a = [name(first, i, init) for i, init in enumerate((3, 0, 0, 0, 3, 0, 1, 0, 0))]                      # 6, 7: e0 free, full
            b = [name(second, i, init) for i, init in enumerate((3, 0, 3, 0, 3, 0, 1, 0, 1, 0, 0, 0, 1, 0))]  # 12, 13: e1 free, full
            name(first, 15, 1), name(second, 15, 1)                               # always free
            by_columns = dict(sizes=[2, 32, PIECE // 64], strides=[PIECE // 64, PIECE // 32, 1])
            x = lambda k, locks: (IN, 1, [(data[f"x{k}{i}"], PIECE, locks[X_FREE], locks[X_FULL]) for i in range(3)], by_columns)

            @mem(first)
            def dma(bd):
                channels(bd, [(IN, 0, [(data[f"w{i}"], PIECE, a[W_FREE], a[W_FULL]) for i in range(3)]), x(0, a)])

            @mem(second)
            def dma(bd):
                channels(bd, [x(1, b), (IN, 0, [(data[f"c{k}"], PIECE, b[C_FREE0 + 2 * k], b[C_FULL0 + 2 * k]) for k in range(2)], by_columns),
                              (OUT, 0, [(data[f"r{k}{i}"], RESULT, b[2 * k + 1], b[2 * k]) for i in range(3) for k in range(2)])])

            shim, side = shims[n // 2], n % 2
            flow(shim, DMA, 0, first, DMA, 0)
            for i, (t, channel) in enumerate(((first, 1), (second, 1), (second, 0))):
                flow(hubs[side * 3 + i], DMA, 0, t, DMA, channel)
            flow(second, DMA, 0, shim, DMA, side)
            shim_dma_allocation(f"r{n}", shim, IN, side)

            for k, t in enumerate((first, second)):
                @core(t, stack_size=STACK)
                def body():
                    run(*[data[name] for name in ORDER.format(k).split()], side * 2 + k)

        for n, (first, second) in enumerate(pairs):
            program(n, first, second)
        for i, shim in enumerate(shims):
            shim_dma_allocation(f"w{i}", shim, OUT, 0)
        kept, full, free_blocks = [], [], []                                       # x: [512 columns][256 columns][set][8 tokens][8 of 32 columns]
        for i, (column, t) in enumerate(zip(HUBS, hubs)):
            shim_dma_allocation(f"x{i}", shims[column], OUT, 1)
            flow(shims[column], DMA, 1, t, DMA, 0)
            kept.append(buffer(t, i32(BLOCKS * 2 * SETS[i % 3] * 8 * HALF), name=f"x_{i}"))
            full.append(lock(t, lock_id=0, init=0, sym_name=f"x_full_{i}"))
            free_blocks.append(lock(t, lock_id=1, init=BLOCKS, sym_name=f"x_free_{i}"))

        big = i32(1 << 28)

        @runtime_sequence(big, big, big, big)
        def sequence(A, B, C, D):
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
            two = chunks == 2

            def keep(passes, blocks):
                """The memory tiles take the x of a step once and send it for every pass."""
                for i, t in enumerate(hubs):
                    sets = SETS[i % 3]
                    size = 2 * sets * 8 * HALF                     # of 512 columns
                    arrive = dma_configure_task(t, IN, 0, repeat_count=blocks - 1)
                    with bds(arrive) as bd:
                        for half in range(2):                      # 256 columns: [8 pairs][set][8 tokens] -> [set][8 tokens][8 pairs]
                            with bd[half]:
                                if half:
                                    use_lock(free_blocks[i], LockAction.AcquireGreaterEqual, value=1)
                                dma_bd(kept[i], sizes=[8, 2 * sets, HALF // 2], strides=[HALF // 2, 4 * HALF, 1], offset=half * size // 2, transfer_len=size // 2, iteration=BdIteration(blocks, size))
                                if half:
                                    use_lock(full[i], LockAction.Release, value=1)
                                EndOp() if half else next_bd(bd[1])
                    first = dma_configure_task(t, OUT, 0, repeat_count=blocks - 1)
                    with bds(first) as bd:
                        with bd[0]:
                            use_lock(full[i], LockAction.AcquireGreaterEqual, value=1)
                            dma_bd(kept[i], offset=0, transfer_len=size, iteration=BdIteration(blocks, size))
                            use_lock(free_blocks[i], LockAction.Release, value=1)
                            EndOp()
                    start([arrive, first])
                    if passes > 1:
                        again = dma_configure_task(t, OUT, 0, repeat_count=passes - 2)
                        with bds(again) as bd:
                            with bd[0]:
                                dma_bd(kept[i], offset=0, transfer_len=blocks * size)
                                EndOp()
                        start([again])

            def product(passes, blocks, weights, results, plans, x, gated=False, now=True):
                """weights: offset of [16][pass][512 columns][4 pieces]. plans, results: (buffer, offset, step) of the 16 parts of chunk 0; step: to those of
                chunk 1. x: [chunk] of (buffer, offset, step) with the distance of the parts. Starts the weights, x (unless now is false) and then the results,
                which come much later: so the NPU does not wait for their descriptors. Returns the tasks of the results and of x."""
                n = passes * blocks
                part = lambda i: weights + i * n * 4 * PIECE
                size, stride = (PIECE, 16 * PIECE) if gated else (8 * RESULT, passes * 8 * RESULT)  # of a pass; the distance of the 16 parts
                sent = []
                for i in range(COLUMNS):
                    sent.append(tasks(f"w{i}", [line(plans[0], plans[1] + (i + 8 * two) * plans[2], PIECE)]))
                    if two:
                        sent.append(tasks(f"w{i}", [line(A, part(i + 8 * h), blocks * 4 * PIECE, BdIteration(passes, blocks * 4 * PIECE) if passes > 1 else None)
                                                    for h in range(2)], passes))
                    else:
                        sent.append(tasks(f"w{i}", [line(A, part(i + 8 * h) + half * 2 * PIECE, 2 * PIECE, BdIteration(n, 4 * PIECE)) for half in range(2) for h in range(2)], n))
                wide = []
                for i in range(len(HUBS)):
                    (memory, at, step), k = x[i // 3 * (two)], i % 3
                    if k < 2:
                        wide.append(tasks(f"x{i}", [(memory, at + k * 4 * HALF, [blocks, 16, 3 * HALF], [PIECE, step, 1], None)]))
                    else:
                        wide.append(tasks(f"x{i}", [(memory, at + 3 * HALF, [16, 2, HALF], [step, 4 * HALF, 1], BdIteration(blocks, PIECE))], blocks))
                start(sent, wide if now else [])
                received = []
                for i in range(PAIRS):
                    column, side = i // 2, i % 2
                    at = lambda part, chunk: results[1] + chunk * results[2] + part * stride
                    if two:                                        # a pair computes the rows of two parts, by turns
                        received.append(tasks(f"r{i}", [line(D, at(column + 8 * h, side), size, BdIteration(passes, size) if passes > 1 else None) for h in range(2)], passes, True))
                    else:
                        received.append(tasks(f"r{i}", [line(D, at(column + 8 * side, 0), passes * size)], token=True))
                start(received)
                return received, wide

            if kind == "product":                                  # B: [chunk][16][plan, x]. D: [chunk][16] results
                passes, = shape
                keep(passes * chunks, 4)
                received, _ = product(passes, 4, 0, (D, 0, PAIRS * passes * 8 * RESULT), (B, 0, 5 * PIECE),
                                      [(B, c * PAIRS * 5 * PIECE + PIECE, 5 * PIECE) for c in range(2)])
                wait(received)
            elif kind == "feed_forward":                           # B: [chunk][16][plan, x]. D: [chunk]{[16][plan, x], [16] results}
                size = PAIRS * (16 * PIECE + 16 * RESULT)
                keep(15 * chunks, 4)
                gates, _ = product(15, 4, 0, (D, PIECE, size), (B, 0, 5 * PIECE), [(B, c * PAIRS * 5 * PIECE + PIECE, 5 * PIECE) for c in range(2)], True)
                keep(2 * chunks, 15)
                rows, wide = product(2, 15, PAIRS * 60 * 4 * PIECE, (D, PAIRS * 16 * PIECE, size), (D, 0, 16 * PIECE),
                                           [(D, c * size + PIECE, 16 * PIECE) for c in range(2)], now=False)
                wait(gates)                                        # x of the second product is complete
                start(wide)
                wait(rows)
            else:                                                  # B: [chunk][16][plan, 2 x (gates, queries)]. D: [chunk]{[16][plan, x], [16] results}
                size, before = PAIRS * (5 * PIECE + 16 * RESULT), None
                for c in range(chunks):
                    received = [tasks(f"r{i}", [(D, c * size + (i * 5 + 1) * PIECE + p * 2 * PART, [2, 2, PART], [PART, 4 * PART, 1], BdIteration(2, 8 * PART))], 2, True)
                                for i in range(PAIRS) for p in range(2)]
                    sent = []
                    for i in range(COLUMNS):                       # the pairs of a column have the same keys
                        at = (c * PAIRS + 2 * i) * 7 * PIECE
                        sent.append(tasks(f"w{i}", [line(B, at, PIECE)]))
                        sent.append(tasks(f"w{i}", [(B, at + PIECE, [2, 6, RESULT], [7 * PIECE, RESULT, 1], BdIteration(2, 3 * PIECE)),
                                                    line(C, i // 2 * STRIDE * 2 * PIECE, shape[c] * 2 * PIECE)], 2))
                    start(received, sent)
                    if before:
                        wait(before[0])
                        free(before[1])
                    before = received, sent
                keep(2 * chunks, 4)
                if two:                                            # the descriptors of the first chunk are free
                    rows, wide = product(2, 4, 0, (D, PAIRS * 5 * PIECE, size), (D, 0, 5 * PIECE), [(D, c * size + PIECE, 5 * PIECE) for c in range(2)], now=False)
                    wait(before[0])
                    start(wide)
                else:
                    rows, wide = product(2, 4, 0, (D, PAIRS * 5 * PIECE, size), (D, 0, 5 * PIECE), [(D, PIECE, 5 * PIECE)] * 2, now=False)
                    wait(before[0])
                    start(wide)
                wait(rows)

    print(ctx.module)
