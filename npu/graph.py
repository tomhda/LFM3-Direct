"""Two sets of 16 cores compute two tokens that follow each other. Every core of a set computes 1/16 of the rows.
A shim channel feeds the two cores with the same rows, one of each set. They are neighbours in a column:
the first one passes its new convolution states to the second one through shared memory.

In a set, four neighbouring cores collect their results through shared memory, one memory tile joins the four groups,
and one stream returns everything to every core of the set and to the host.
A stage description in the stream tells the cores what to compute, so one xclbin runs every layer."""
import sys
import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
from aie.extras.dialects import arith, memref
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.helpers.dialects.scf import _for as loop

stride, chunks, rounds = map(int, sys.argv[1:4])  # chunks of a stream, chunks sent of it, result rounds
i32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
f32 = lambda n: np.ndarray[(n,), np.dtype[np.float32]]
P, C = ObjectFifoPort.Produce, ObjectFifoPort.Consume
CORES, GROUP, SETS = 16, 4, 2
W, BLOCK, STAGE, NARROW, WIDE = 2304, 64, 16, 1088, 4096  # words, as in layout.h
FIELDS = ("rounds", "sub", "round_chunks", "groups", "group_chunks", "before", "blocks")  # Stage words 1..7
TAIL, STAGES, SENDS = 10, 11, 12

with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def design():
        n32 = np.int32
        f = {name: external_func(name, inputs=args, link_with="lfm3.o") for name, args in dict(
            init_state=[i32(W), i32(STAGE), f32(2048)],
            init_x=[i32(W), i32(STAGE), i32(NARROW), i32(WIDE)],
            stream_product=[i32(STAGE), n32, n32, i32(NARROW), i32(W), f32(384)],
            plain_product=[i32(STAGE), n32, n32, i32(NARROW), i32(WIDE), i32(W), f32(384)],
            make_stream=[i32(STAGE), n32, f32(384), i32(BLOCK)],
            take_stream=[i32(STAGE), n32, i32(BLOCK * CORES), i32(WIDE)],
            make_square=[f32(384), i32(BLOCK)],
            take_square=[i32(BLOCK * CORES), f32(96)],
            make_tail=[i32(STAGE), n32, n32, n32, f32(384), i32(W), f32(2048), f32(96), f32(32), i32(BLOCK)],
            take_tail=[i32(STAGE), n32, i32(BLOCK * CORES), f32(2048), f32(96), i32(WIDE)],
            skip=[i32(W)],
            send_one=[i32(BLOCK), i32(BLOCK)],
            send_two=[i32(BLOCK), i32(BLOCK), i32(BLOCK * 2)],
            send_four=[i32(BLOCK * 2), i32(BLOCK), i32(BLOCK), i32(BLOCK * 4)],
            finish=[i32(STAGE), i32(W), f32(2048), f32(96), i32(NARROW)]).items()}
        shims = [tile(i, 0) for i in range(8)]
        hubs = [tile(3, 1), tile(4, 1)]
        tiles = [[tile(i, row) for row in rows for i in range(8)] for rows in ((2, 5), (3, 4))]

        w = [object_fifo(f"w{n}", shims[n % 8], [tiles[s][n] for s in range(SETS)], 2, i32(W)) for n in range(CORES)]
        link = [object_fifo(f"link{n}", tiles[0][n], tiles[1][n], 2, f32(32)) for n in range(CORES)]
        # In a group of four, core 0 sends to core 1, cores 1 and 3 to core 2, and core 2 to the memory tile.
        y, every = [], []
        for s in range(SETS):
            y.append([])
            for n, t in enumerate(tiles[s]):
                to, blocks = {0: (n + 1, 1), 1: (n + 1, 2), 2: (None, 4), 3: (n - 1, 1)}[n % GROUP]
                y[s].append(object_fifo(f"y{s}_{n}", t, hubs[s] if to is None else tiles[s][to], 2, i32(BLOCK * blocks)))
            every.append(object_fifo(f"every{s}", hubs[s], [*tiles[s], shims[3 + s]], 2, i32(BLOCK * CORES)))
            object_fifo_link(y[s][2::GROUP], every[s], [i * BLOCK * GROUP for i in range(CORES // GROUP)], [])

        def program(set, n, t):
            name = f"{set}_{n}"
            stage, h, scratch = buffer(t, i32(STAGE), name=f"stage{name}"), buffer(t, f32(2048), name=f"h{name}"), buffer(t, f32(96), name=f"scratch{name}")
            narrow, wide = buffer(t, i32(NARROW), name=f"narrow{name}"), buffer(t, i32(WIDE), name=f"wide{name}")
            own, block = buffer(t, f32(384), name=f"own{name}"), buffer(t, i32(BLOCK), name=f"block{name}")
            out_of, everything, port = y[set], every[set], C if set else P

            @core(t, stack_size=3072)
            def body():
                field = lambda i: memref.load(stage, [arith.constant(i, index=True)])
                number = lambda i: arith.index_cast(i, to=T.i32())

                def product(name, i, count, *x):
                    for c in loop(0, count):
                        f[name](stage, number(i), number(c), *x, w[n].acquire(C, 1), own)
                        w[n].release(C, 1)

                def exchange(make, take):
                    make(block)
                    out = out_of[n].acquire(P, 1)
                    if n % GROUP == 1:
                        f["send_two"](out_of[n - 1].acquire(C, 1), block, out)
                        out_of[n - 1].release(C, 1)
                    elif n % GROUP == 2:
                        f["send_four"](out_of[n - 1].acquire(C, 1), block, out_of[n + 1].acquire(C, 1), out)
                        out_of[n - 1].release(C, 1)
                        out_of[n + 1].release(C, 1)
                    else:
                        f["send_one"](block, out)
                    out_of[n].release(P, 1)
                    take(everything.acquire(C, 1))
                    everything.release(C, 1)

                for _ in loop(0, 0x7FFFFFFF):
                    for s in range(SETS):
                        for init, args in ("init_state", (stage, h)), ("init_x", (stage, narrow, wide)):
                            chunk = w[n].acquire(C, 1)
                            f[init](chunk, *args) if s == set else f["skip"](chunk)
                            w[n].release(C, 1)
                    for _ in loop(0, field(STAGES)):
                        s = {name: field(i + 1) for i, name in enumerate(FIELDS)}
                        for r in loop(0, s["rounds"]):
                            for i in loop(0, s["sub"]):
                                product("stream_product", i, s["round_chunks"], narrow)
                            for i in loop(0, field(SENDS)):
                                exchange(lambda b: f["make_stream"](stage, number(i), own, b), lambda b: f["take_stream"](stage, number(r), b, wide))
                        for g in loop(0, s["groups"]):
                            product("plain_product", g, s["group_chunks"], narrow, wide)
                        for _ in loop(0, field(TAIL)):
                            tail = w[n].acquire(C, 1)
                            for _ in loop(0, s["before"]):
                                exchange(lambda b: f["make_square"](own, b), lambda b: f["take_square"](b, scratch))
                            for r in loop(0, s["blocks"]):
                                states = link[n].acquire(port, 1)
                                f["make_tail"](stage, number(r), n, set, own, tail, h, scratch, states, block)
                                link[n].release(port, 1)
                                exchange(lambda b: None, lambda b: f["take_tail"](stage, number(r), b, h, scratch, wide))
                            f["finish"](stage, tail, h, scratch, narrow)
                            w[n].release(C, 1)

        for s in range(SETS):
            for n, t in enumerate(tiles[s]):
                program(s, n, t)

        align = 512 * 1024 // 4
        step = -(-stride * W // align) * align  # words between the streams, as in engine.cpp

        results = rounds * BLOCK * CORES

        @runtime_sequence(i32(step * CORES), i32(results * SETS))
        def run(A, D):
            for s in range(SETS):
                npu_dma_memcpy_nd(every[s], 0, D, offsets=[0, 0, 0, s * results], sizes=[1, 1, 1, results])
            for i, fifo in enumerate(w):
                npu_dma_memcpy_nd(fifo, 1 + i // 8, A, offsets=[0, 0, 0, i * step], sizes=[1, 1, 1, chunks * W])
            dma_wait(*every)

    print(ctx.module)
