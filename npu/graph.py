"""16 cores, two per column, each fed by its own shim channel. Every core computes 1/16 of the rows.

Four neighbouring cores collect their results through shared memory, one memory tile joins the four groups,
and one stream returns everything to every core and to the host.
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
CORES, GROUP = 16, 4
W, BLOCK, STAGE, NARROW, WIDE = 2304, 64, 16, 1088, 4096  # words, as in layout.h
FIELDS = ("rounds", "sub", "round_chunks", "groups", "group_chunks", "before", "blocks")  # Stage words 1..7
TAIL, STAGES = 10, 11

with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def design():
        n32 = np.int32
        f = {name: external_func(name, inputs=args, link_with="lfm3.o") for name, args in dict(
            init_state=[i32(W), i32(STAGE), f32(2048)],
            init_x=[i32(W), i32(STAGE), i32(NARROW), i32(WIDE)],
            clear_acc=[f32(32)],
            stash=[f32(32), n32, f32(384)],
            stream_product=[n32, i32(NARROW), i32(W), f32(32)],
            plain_product=[i32(STAGE), n32, i32(NARROW), i32(WIDE), i32(W), f32(32)],
            make_stream=[i32(STAGE), f32(384), i32(BLOCK)],
            take_stream=[i32(STAGE), n32, i32(BLOCK * CORES), i32(WIDE)],
            make_square=[f32(384), i32(BLOCK)],
            take_square=[i32(BLOCK * CORES), f32(96)],
            make_tail=[i32(STAGE), n32, n32, f32(384), i32(W), f32(2048), f32(96), i32(BLOCK)],
            take_tail=[i32(STAGE), n32, i32(BLOCK * CORES), f32(2048), f32(96), i32(WIDE)],
            send_one=[i32(BLOCK), i32(BLOCK)],
            send_two=[i32(BLOCK), i32(BLOCK), i32(BLOCK * 2)],
            send_four=[i32(BLOCK * 2), i32(BLOCK), i32(BLOCK), i32(BLOCK * 4)],
            finish=[i32(STAGE), i32(W), f32(2048), f32(96), i32(NARROW)]).items()}
        shims = [tile(i, 0) for i in range(8)]
        hub = tile(3, 1)
        cores = [tile(i // 2, 2 + i % 2) for i in range(CORES)]

        w = [object_fifo(f"w{n}", shims[n // 2], t, 2, i32(W)) for n, t in enumerate(cores)]
        # In a group of four, core 1 sends to core 0, cores 0 and 3 to core 2, and core 2 to the memory tile.
        y = []
        for n, t in enumerate(cores):
            to, blocks = {0: (cores[(n + 2) % CORES], 2), 1: (cores[n - 1], 1), 2: (hub, 4), 3: (cores[n - 1], 1)}[n % GROUP]
            y.append(object_fifo(f"y{n}", t, to, 2, i32(BLOCK * blocks)))
        every = object_fifo("every", hub, [*cores, shims[3]], 2, i32(BLOCK * CORES))
        object_fifo_link(y[2::GROUP], every, [i * BLOCK * GROUP for i in range(CORES // GROUP)], [])

        def program(n, t):
            stage, h, scratch = buffer(t, i32(STAGE), name=f"stage{n}"), buffer(t, f32(2048), name=f"h{n}"), buffer(t, f32(96), name=f"scratch{n}")
            narrow, wide = buffer(t, i32(NARROW), name=f"narrow{n}"), buffer(t, i32(WIDE), name=f"wide{n}")
            own, acc = buffer(t, f32(384), name=f"own{n}"), buffer(t, f32(32), name=f"acc{n}")
            block = buffer(t, i32(BLOCK), name=f"block{n}")

            @core(t, stack_size=3072)
            def body():
                field = lambda i: memref.load(stage, [arith.constant(i, index=True)])
                number = lambda i: arith.index_cast(i, to=T.i32())

                def products(name, count, *x, first=()):
                    f["clear_acc"](acc)
                    for c in loop(0, count):
                        f[name](*first, number(c), *x, w[n].acquire(C, 1), acc)
                        w[n].release(C, 1)

                def exchange(make, take):
                    make(block)
                    out = y[n].acquire(P, 1)
                    if n % GROUP == 0:
                        f["send_two"](block, y[n + 1].acquire(C, 1), out)
                        y[n + 1].release(C, 1)
                    elif n % GROUP == 2:
                        f["send_four"](y[n - 2].acquire(C, 1), block, y[n + 1].acquire(C, 1), out)
                        y[n - 2].release(C, 1)
                        y[n + 1].release(C, 1)
                    else:
                        f["send_one"](block, out)
                    y[n].release(P, 1)
                    take(every.acquire(C, 1))
                    every.release(C, 1)

                for _ in loop(0, 0x7FFFFFFF):
                    f["init_state"](w[n].acquire(C, 1), stage, h)
                    w[n].release(C, 1)
                    f["init_x"](w[n].acquire(C, 1), stage, narrow, wide)
                    w[n].release(C, 1)
                    for _ in loop(0, field(STAGES)):
                        s = {name: field(i + 1) for i, name in enumerate(FIELDS)}
                        for r in loop(0, s["rounds"]):
                            for i in loop(0, s["sub"]):
                                products("stream_product", s["round_chunks"], narrow)
                                f["stash"](acc, number(i), own)
                            exchange(lambda b: f["make_stream"](stage, own, b), lambda b: f["take_stream"](stage, number(r), b, wide))
                        for g in loop(0, s["groups"]):
                            products("plain_product", s["group_chunks"], narrow, wide, first=(stage,))
                            f["stash"](acc, number(g), own)
                        for _ in loop(0, field(TAIL)):
                            tail = w[n].acquire(C, 1)
                            for _ in loop(0, s["before"]):
                                exchange(lambda b: f["make_square"](own, b), lambda b: f["take_square"](b, scratch))
                            for r in loop(0, s["blocks"]):
                                exchange(lambda b: f["make_tail"](stage, number(r), n, own, tail, h, scratch, b),
                                         lambda b: f["take_tail"](stage, number(r), b, h, scratch, wide))
                            f["finish"](stage, tail, h, scratch, narrow)
                            w[n].release(C, 1)

        for n, t in enumerate(cores):
            program(n, t)

        align = 512 * 1024 // 4
        step = -(-stride * W // align) * align  # words between the streams, as in engine.cpp

        @runtime_sequence(i32(step * CORES), i32(rounds * BLOCK * CORES))
        def run(A, D):
            npu_dma_memcpy_nd(every, 0, D, sizes=[1, 1, 1, rounds * BLOCK * CORES])
            for i, fifo in enumerate(w):
                npu_dma_memcpy_nd(fifo, 1 + i % 2, A, offsets=[0, 0, 0, i * step], sizes=[1, 1, 1, chunks * W])
            dma_wait(every)

    print(ctx.module)
