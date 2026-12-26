"""Write product.s, the inner product of the prompt kernel, from the modulo schedule below.

    void product(const int32 *x, const Piece *weights, float *out, const Constant *constant)

out += weights * x for 8 tokens: 4 x 8 rows, 8 blocks of 32 columns; see prompt.cc for the layouts. With x = hi + lo, a block is

    dm1 = sum(hi * weights)             4 products
    dm2 = sum(lo * weights)             4 products
    y2 = bf16(dm1)                      dm0 += y2 * scale
    dm2 = dm2 + dm1 - y2                dm0 += bf16(dm2) * scale

A block starts every 12 cycles. Eight blocks and the time of one more, in which dm0 changes, make a row of 108 cycles.
Registers: p0 x, p1 x FIFO, p2 and p3 out (load and store), p4 scale, p5 weights, y0 1.0, y1 scale, x2, x5 and x10 weights.

The pipeline has no interlocks. A result is ready after 7 cycles for a load, 8 for a FIFO pop, 2 for a conversion or a move, and for an
accumulator after 3 for the next accumulation and 6 for a conversion or a store. FIFO pops and conversions share a write port of the
vector registers, slot B loads another one: results that reach a port in the same cycle are lost, and the assembler does not report it.
The latencies and ports are those of AIE2PGenSchedule.td in llvm-aie. The FIFO of p1 is lf1, with its position in r25: the assembler
encodes these for p1 whatever the source says. The fill and the pops of a block load the 576 bytes that the block takes, so the FIFO is
empty after each block. The start of the next row overlaps the end of a row; after the last row it only reads memory behind the inputs
and writes registers.
"""
import sys

PERIOD, BLOCKS, ROWS = 12, 8, 4
ROW = PERIOD * (BLOCKS + 1)
A, B, ST, X, MV, V = range(6)                                                   # the slots of an instruction bundle
IDLE = "nopa", "nopb", "nops", "nopx", "nopm", "nopv"

POP, UNPACK = "vlda.pop.576 ex{}, [p1, lf1, r25]", "vldb.unpack x{}, unpacksign1, [p5], #0x20"
BLOCK = [                                                                       # (cycle, slot, instruction)
    (-12, A, "vlda.fill.512 [p1, lf1, r25]"),
    (-11, A, POP.format(7)), (-10, A, POP.format(6)), (-9, A, POP.format(9)), (-8, A, POP.format(4)),
    (-7, A, POP.format(7)), (-6, A, POP.format(8)), (-5, A, POP.format(6)), (-1, A, POP.format(3)),
    (-7, B, UNPACK.format(5)), (-4, B, UNPACK.format(10)), (-1, B, UNPACK.format(2)), (2, B, UNPACK.format(10)),
    (0, V, "vmul.f dm3, ex7, ex5, r3"), (1, V, "vmul.f dm4, ex6, ex5, r3"),
    (3, V, "vmac.f dm3, dm3, ex9, ex10, r3"), (4, V, "vmac.f dm4, dm4, ex4, ex10, r3"),
    (6, V, "vmac.f dm3, dm3, ex7, ex2, r3"), (7, V, "vmac.f dm4, dm4, ex8, ex2, r3"),
    (9, V, "vmac.f dm1, dm3, ex6, ex10, r3"), (10, V, "vmac.f dm2, dm4, ex3, ex10, r3"),
    (13, B, "vldb.128 wl2, [p4], #0x10"), (20, MV, "vextbcst.128 x2, x2, #0x0"), (21, MV, "vextbcst.128 x3, x2, #0x0"),
    (16, ST, "vconv.bf16.fp32 x4, cml1"), (18, ST, "vconv.bf16.fp32 x5, cmh1"),
    (20, V, "vaddmsc.f dm2, dm2, dm1, y2, y0, r5"), (23, V, "vmac.f dm0, dm0, y2, y1, r4"),
    (26, ST, "vconv.bf16.fp32 x5, cmh2"), (27, ST, "vconv.bf16.fp32 x4, cml2"), (29, V, "vmac.f dm0, dm0, y2, y1, r4"),
]
CHANGE = [                                                                      # dm0 of the row from memory, and back
    (3, B, "vldb x11, [p2], #0x40"), (11, MV, "vmov bmll0, x11"), (6, B, "vldb x11, [p2], #0x40"), (13, MV, "vmov bmlh0, x11"),
    (7, B, "vldb x11, [p2], #0x40"), (14, MV, "vmov bmhl0, x11"), (10, A, "vlda bmhh0, [p2], #0x140"),
    (119, ST, "vst bmll0, [p3], #0x40"), (120, ST, "vst bmlh0, [p3], #0x40"), (121, ST, "vst bmhl0, [p3], #0x40"),
    (122, ST, "vst bmhh0, [p3], #0x140"), (84, MV, "mov p1, p0"),
]
PORTS = {                                                                       # (register file port, cycles after the issue)
    "vlda.pop.576": [("write A", 7)], "vconv.bf16.fp32": [("write A", 1)],
    "vldb.unpack": [("write B", 6)], "vldb.128": [("write B", 6)], "vldb": [("write B", 6)],
    "vlda": [("accumulator write", 6)], "vmov": [("accumulator write", 1)],
}
SETUP = """mova dj0, #0x48; mov p4, p1
lda r6, [p3, dj0]; mov p5, p1
mova dj0, #0x4c; mov p1, p0
lda r7, [p3, dj0]
mova r2, #0x4; mov p3, p2
mova r25, #0x0
movxm r0, #0x3f80
movxm ls, #.Lrow
movxm le, #.Lrow_end
vbcst.16 x0, r0
mov el2, r6
mov el5, r6
mov el10, r6
mov eh2, r7
mov eh5, r7
mov eh10, r7
movxm m0, #0x200
padda [p5], m0; mov crunpacksize, #0x0
mova r3, #0x30c; vmov x1, x0
mova r4, #0x33c
mova r5, #0x3c
add.nc lc, r2, #0x0
nop
nop"""


def bundle(row):
    scalar = [row.get(s, IDLE[s]) for s in (X, MV)] if X in row or MV in row else ["nopxm"]
    return " ; ".join([row.get(s, IDLE[s]) for s in (A, B, ST)] + scalar + [row.get(V, IDLE[V])])


def main(path):
    ops = [(cycle + block * PERIOD, slot, text) for block in range(BLOCKS) for cycle, slot, text in BLOCK] + CHANGE
    taken = {}
    for cycle, slot, text in ops:
        for port, delay in [(f"slot {slot}", 0)] + PORTS.get(text.split()[0], []):
            key = port, (cycle + delay) % ROW
            assert key not in taken, f"{key}: {taken[key]} / {text}"
            taken[key] = text

    first, last = min(cycle for cycle, *_ in ops), max(cycle for cycle, *_ in ops)
    start = last + 1 - ROW                                                      # the loop runs from here, one row per pass
    before, loop = [{} for _ in range(start - first)], [{} for _ in range(ROW)]
    for cycle, slot, text in ops:
        loop[(cycle - start) % ROW][slot] = text
        if cycle < start:
            before[cycle - first][slot] = text

    lines = ['.section .text.product,"ax",@progbits', ".globl product", ".p2align 4", ".type product,@function", "product:"] + SETUP.split("\n")
    # The bundles before the loop have the full 16 bytes: the loop must start on a 16-byte boundary, and padding would take a cycle.
    lines += [".p2align 4"] + [bundle(row) for row in before]
    lines += [".Lrow:"] + [bundle(row) for row in loop[:-1]] + [".Lrow_end:", bundle(loop[-1])]
    lines += ["ret lr"] + ["nop"] * 6 + [".size product, .-product"]            # the last results reach the registers before the return
    with open(path, "w", newline="\n") as file:
        file.write("".join(line + "\n" for line in lines))


main(sys.argv[1])
