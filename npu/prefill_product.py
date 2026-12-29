"""Write prefill.s, the inner loops of the prefill kernel, from the schedules below.

    void products(const Job *jobs, const int32 *own, const int32 *other, int32_t other_ready, int32_t ready)       see prefill_chain.py
    void expand(const void *scale, const void *value, void *to, const void *table)       a piece of 4-bit weights as bfp16 numbers

expand: 64 columns of 16 rows in 42 cycles. ex6 to ex9 are diag(scale) for 8 rows and 32 columns each; the product with the values has the
scales in it.

The pipeline has no interlocks. A result is ready after 8 cycles for a FIFO pop, 7 for a load, 6 from an accumulator to a store. The latencies
are those of AIE2PGenSchedule.td in llvm-aie. The iterations overlap: the schedule is a table of all cycles, in which the equal ones in the
middle become a hardware loop. FIFO: sf with its position in r26 for the output."""
import sys

from prefill_chain import products

A, B, ST, X, MV, V = range(6)                                      # the slots of an instruction bundle
IDLE = "nopa", "nopb", "nops", "nopx", "nopm", "nopv"


def expand():
    ops = []
    for b in range(8):                                             # 64 columns x 16 rows
        c = 42 * b
        for j in range(16):                                        # 8 columns x 8 rows
            m = (2, 5)[j % 2]
            ops += [(c - 13 + 2 * j, B, f"vldb.unpack x{m}, unpacksign1, [p1], #0x20"), (c - 6 + 2 * j, V, f"vmul.f dm0, ex{6 + j // 8 * 2 + j % 2}, ex{m}, r2"),
                    (c + 2 * j, ST, "vst.push.576.conv.bfp16ebs8.fp32 dm0, [p2, sf, r26]"), (c + 2 * j + 1, ST, "vst.flush.512.conv [p2, sf, r26]")]
        for e, (load, low, high, convert) in enumerate(((10, 19, 21, 32), (14, 23, 25, 33), (16, 26, 27, 35), (19, 28, 29, 37))):
            x, d = (0, 3)[e % 2], (1, 2, 3, 1)[e]                  # diag(scale) of 8 rows, during the block before
            ops += [(c - 42 + at, slot, text) for at, slot, text in (
                (load, B, "vldb.128 wl11, [p0], #0x10"), (low - 2, MV, f"vextbcst.128 x{x}, x11, #0x0"), (low, V, f"vmul.f dm{d}, x{x}, x4, r1"),
                (high, V, f"vmul.f dm4, x{x}, x1, r1"), (high + 6, MV, f"vmov cmh{d}, cml4"), (convert, ST, f"vconv.bfp16ebs8.fp32 ex{6 + e}, dm{d}"))]
    setup = ["lda r6, [p3, #0x0]", "lda r7, [p3, #0x4]", "vldb x4, [p3, #0x40]", "vldb x1, [p3, #0x80]", "mov crunpacksize, #0x0", "movx r26, #0x0",
             "movx r1, #0x33c", "movx r2, #0x30c", "mov el2, r6", "mov el5, r6", "mov eh2, r7", "mov eh5, r7"]
    return setup, ops, 42, -8


def bundle(row):
    scalar = [row.get(s, IDLE[s]) for s in (X, MV)] if X in row or MV in row else ["nopxm"]
    return " ; ".join([row.get(s, IDLE[s]) for s in (A, B, ST)] + scalar + [row.get(V, IDLE[V])])


def function(name, setup, ops, period, begin):
    table = {}
    for cycle, slot, text in ops:
        assert slot not in table.setdefault(cycle, {}), (name, cycle, table[cycle], text)
        table[cycle][slot] = text
    row = lambda c: bundle(table.get(c, {}))
    first, end = min(table), max(table)
    count = 1
    while all(row(c) == row(c + count * period) for c in range(begin, begin + period)):
        count += 1
    lines = [f'.section .text.{name},"ax",@progbits', f".globl {name}", ".p2align 4", f".type {name},@function", f"{name}:"] + setup
    lines += [f"movxm ls, #.L{name}", f"movxm le, #.L{name}_end", f"mova r0, #{count}", "add.nc lc, r0, #0x0", ".p2align 4"]
    lines += [row(c) for c in range(first, begin)]
    lines += [f".L{name}:"] + [row(c) for c in range(begin, begin + period - 1)] + [f".L{name}_end:", row(begin + period - 1)]
    lines += [row(c) for c in range(begin + count * period, end + 1)] + ["ret lr"] + ["nop"] * 5 + [f".size {name}, .-{name}"]
    return lines


with open(sys.argv[1], "w", newline="\n") as file:
    file.write("\n".join(products("products")) + "\n")
    file.write("\n".join(function("expand", *expand())) + "\n")
