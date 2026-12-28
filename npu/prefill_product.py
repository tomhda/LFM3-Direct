"""Write prefill.s, the inner loops of the prefill kernel, from the schedules below.

    void product0(const int32 *x, const int32 *weights, float *out)       out += weights * x for 8 tokens, 32 rows and 256 columns
    void product1(const int32 *x, const int32 *weights, float *out)       the same with the other 8 tokens of x
    void expand(const void *scale, const void *value, void *to, const void *table)       a piece of 4-bit weights as bfp16 numbers

product: 8 products of 8 x 8 x 8 values for every 16 columns, in 9 cycles. dm0 to dm3 are the sums of 8 rows each.
expand: 32 columns in 42 cycles. ex6 to ex9 are diag(scale) for 8 rows each; the product with the values has the scales in it.

The pipeline has no interlocks. A result is ready after 8 cycles for a FIFO pop, 7 for a load, 6 from an accumulator to a store. The latencies
are those of AIE2PGenSchedule.td in llvm-aie. The iterations overlap: the schedule is a table of all cycles, in which the equal ones in the
middle become a hardware loop. FIFOs: lf0 with its position in r24 for x (p0), lf1 with r25 for the weights (p1), sf with r26 for the output."""
import sys

A, B, ST, X, MV, V = range(6)                                      # the slots of an instruction bundle
IDLE = "nopa", "nopb", "nops", "nopx", "nopm", "nopv"
X_POP, X_FILL = "vlda.pop.576 ex{}, [p0, lf0, r24]", "vlda.fill.512 [p0, lf0, r24]"
W_POP, W_FILL = "vldb.pop.576 ex{}, [p1, lf1, r25]", "vldb.fill.512 [p1, lf1, r25]"
SUMS = [f"bm{part}{i}" for i in range(4) for part in ("ll", "lh", "hl", "hh")]


def product(second):
    """Setup, instructions with their cycles, period, and the first cycle of the loop.

    x alternates between the first and the last 8 tokens: a pop into ex6 skips the others."""
    ops = []
    for v in range(16):                                            # 16 columns
        b = 9 * v
        if v % 2 == 0:
            ops.append((b - 10, A, X_FILL))
        ops.append((b - 9, B, W_FILL))
        for k in range(2):
            c = b + 4 * k
            ops += [(c - 8, A, X_POP.format(4 + k)), (c - (9 if second else 7), A, X_POP.format(6))]
            for i in range(4):
                ops += [(c - 8 + i, B, W_POP.format(i)), (c + i, V, f"vmac.f dm{i}, dm{i}, ex{4 + k}, ex{i}, r3")]
    last, taken, free, c = 9 * 15 + 4, {c for c, slot, _ in ops if slot == A}, [], -4
    while len(free) < 16:                                          # the sums are loaded in the last free cycles before their first use
        if c not in taken:
            free.append(c)
        c -= 1
    step = lambda n: "#0x140" if n % 4 == 3 else "#0x40"           # to the next 8 rows
    for n, (at, name) in enumerate(zip(sorted(free), SUMS)):
        assert at + 7 <= n // 4, (at, n)
        ops.append((at, A, f"vlda {name}, [p2], {step(n)}"))
    ops += [(last + 6 + n, ST, f"vst {name}, [p3], {step(n)}") for n, name in enumerate(SUMS)]
    return ["mova r24, #0x0; mov p3, p2", "mova r25, #0x0", "mova r3, #0x30c"], ops, 18, 0


def expand():
    ops = []
    for b in range(8):                                             # 32 columns
        c = 42 * b
        for j in range(16):                                        # 8 columns x 8 rows
            m = (2, 5)[j % 2]
            ops += [(c - 13 + 2 * j, B, f"vldb.unpack x{m}, unpacksign1, [p1], #0x20"), (c - 6 + 2 * j, V, f"vmul.f dm0, ex{6 + j % 4}, ex{m}, r2"),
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
    for name, *parts in ("product0", *product(False)), ("product1", *product(True)), ("expand", *expand()):
        file.write("\n".join(function(name, *parts)) + "\n")
