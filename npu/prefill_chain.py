"""products(jobs, own weights, other weights, lock to acquire, lock to release): 16 products of 16 tokens, 16 rows and 256 columns without a gap between them.
jobs: 4 times {x, sums of the own rows, sums of the other rows, lock of x to acquire, lock to release}, then one more with a lock that is always free.
A job has 4 parts: (own weights, other weights) x (first 16 rows, last 16). A part needs 128 cycles for its multiplications, one in every cycle: each
group of 8 x 8 values of x and of the weights is loaded once and used twice, so that the FIFOs have time for their 9th load. The sums of the next one
are loaded, and those of the last one stored, meanwhile. With the other two locks, the two cores start every job at the same time: otherwise both would
read the same weights at once, and wait for each other in every part. The loop over the jobs is modulo scheduled: its end is the beginning of the next job."""
import sys
A, B, ST, X, MV, V, LNG = range(7)
MEET = 12                                                          # cycles from the signal for the other core to the wait for its one
PERIOD, PARTS, JOBS = 32, 4, 5                                     # PERIOD: of the loop inside a part. JOBS: enough to see the steady state
IDLE = "nopa", "nopb", "nops", "nopx", "nopm", "nopv"
X_POP, X_FILL = "vlda.pop.576 ex{}, [p0, lf0, r24]", "vlda.fill.512 [p0, lf0, r24]"
W_POP, W_FILL = "vldb.pop.576 ex{}, [p1, lf1, r25]", "vldb.fill.512 [p1, lf1, r25]"
QUARTER = "ll", "lh", "hl", "hh"


class Conflict(Exception):
    pass


def data(gaps):
    """The multiplications, loads and stores of all parts. gaps: cycles from the start of each part to that of the next one."""
    table = {}

    def put(c, slot, text, n):
        row = table.setdefault(c, {})
        if slot in row:
            raise Conflict((c, slot, text, row))
        row[slot] = text, n // PARTS

    count = len(gaps)
    base = [sum(gaps[:n]) for n in range(count)]
    regs, spare = [[0, 1, 2, 3]], 4                                # of the 4 groups of rows. The next part starts with the free one
    for n in range(1, PARTS):
        last = regs[-1]
        regs.append([spare, *last[:3]])
        spare = last[3]
    regs = regs * (count // PARTS)
    for n, start in enumerate(base):
        for c in range(start, start + 128, 4):                     # 8 columns: (first 8 rows, last 8) x (first 8 tokens, last 8)
            if (c - start) % 16 == 0:
                put(c - 9, A, X_FILL, n)                           # 8 pops take 9 loads
                put(c - 9, B, W_FILL, n)
            for i in range(2):
                put(c - 8 + i, A, X_POP.format(4 + i), n)
                put(c - 8 + 2 * i, B, W_POP.format(i), n)
            for i in range(4):
                put(c + i, V, f"vmac.f dm{regs[n][i]}, dm{regs[n][i]}, ex{4 + i % 2}, ex{i // 2}, r3", n)
    loads, stores = [], []
    for n, start in enumerate(base):
        at, mine = -999, []
        for m in range(16):
            i, q = divmod(m, 4)
            at = max(at + 1, start + 124 + i + 6)
            while ST in table.get(at, {}):
                at += 1
            put(at, ST, f"vst bm{QUARTER[q]}{regs[n][i]}, [p3], #0x40", n)
            mine.append(at)
        if stores and mine[0] <= stores[-1][-1] + 1:
            raise Conflict("stores")
        stores.append(mine)
    for n, start in enumerate(base):                               # as late as possible
        limit, mine = 10 ** 9, []
        for m in reversed(range(16)):
            i, q = divmod(m, 4)
            at = min(limit - 1, start + i - 7)
            while A in table.get(at, {}):
                at -= 1
            for old in range(n):                                   # the register is free after it has been stored
                if regs[n][i] in regs[old] and at < stores[old][regs[old].index(regs[n][i]) * 4 + q] - 6:
                    raise Conflict(("load", n, m, at))
            put(at, A, f"vlda bm{QUARTER[q]}{regs[n][i]}, [p2], #0x40", n)
            mine.append(at)
            limit = at
        mine.reverse()
        if loads and mine[0] <= loads[-1][-1] + 2:
            raise Conflict("loads")
        loads.append(mine)
    return table, base, loads, stores


def find_gaps():
    for inner in range(128, 200):
        for outer in range(inner, 220):
            try:
                gaps = ([inner] * (PARTS - 1) + [outer]) * JOBS
                data(gaps)
                return gaps
            except Conflict:
                pass
    raise SystemExit("no schedule")


def bundle(row):
    row = {slot: text for slot, (text, _) in row.items()}
    scalar = [row[LNG]] if LNG in row else [row.get(s, IDLE[s]) for s in (X, MV)] if X in row or MV in row else ["nopxm"]
    return " ; ".join([row.get(s, IDLE[s]) for s in (A, B, ST)] + scalar + [row.get(V, IDLE[V])])


def products(name):
    gaps = find_gaps()
    table, base, loads, stores = data(gaps)
    period, middle = sum(gaps[:PARTS]), PARTS * 2                  # middle: the first part of a job with neighbours on both sides
    origin = base[middle]
    at = lambda n: base[middle + n] - origin                       # relative to the start of a job
    load, store = (lambda n: [c - origin for c in loads[middle + n]]), (lambda n: [c - origin for c in stores[middle + n]])
    row = lambda c: bundle(table.get(c, {}))
    same = lambda c: all(row(origin + i) == row(origin + i + PERIOD * k) for i in range(c, c + PERIOD) for k in (1, 2))
    loop = [next(c for c in range(at(n) - 1, at(n) + PERIOD) if same(c)) for n in range(PARTS + 1)]   # where the inner loops start
    inside = lambda c: any(c0 <= c < c0 + 3 * PERIOD for c0 in loop)

    def place(text, slot, low, high, own=False):
        """In the first cycle from low to high that is free in every job and not in an inner loop. own: also a part of the head of the first job."""
        taken = {X, MV, LNG} if slot == LNG else {slot, LNG} if slot in (X, MV) else {slot}
        for c in range(low, high + 1):
            cells = {job: table.setdefault(job * period + c, {}) for job in range(-1, JOBS + 1)}
            if not inside(c) and not any(cell.keys() & taken for cell in cells.values()):
                for job, cell in cells.items():
                    cell[slot] = text, job if own else None
                return c
        raise SystemExit(f"no place for {text}: {low} to {high}")

    for n in range(1, PARTS):
        end = loop[n - 1] + 3 * PERIOD
        place("mov p0, r18", MV, at(n - 1) + 118, at(n) - 10, True)
        if n == 2:                                                 # the weights and the sums of the last 16 rows follow those of the first
            place("mov p1, r5", MV, at(n - 1) + 119, at(n) - 10, True)
            place("mov p2, r22", MV, load(n - 1)[-1] + 1, load(n)[0] - 2, True)
            last = place("mov p3, r22", MV, store(n - 1)[-1] + 1, store(n)[0] - 2, True)
        place(f"movxm ls, #.L{name}{n}", LNG, end, loop[n] - 8, True)
        place(f"movxm le, #.L{name}{n}_end", LNG, end, loop[n] - 8, True)
        place("add.nc lc, r0, #0x0", MV, end, loop[n] - 8, True)
    # To the next job. A loaded register is ready after 7 cycles
    three, four, ready, now = at(PARTS - 1), at(PARTS), {}, last
    end = loop[PARTS - 1] + 3 * PERIOD
    place(f"jnz r17, #.L{name}0", LNG, loop[PARTS] - 6, loop[PARTS] - 6)
    released = place("rel r28, r16", X, three + 117 + 5, four - 8)
    for r in ("r18", "r20", "r22", "r26", "r28"):
        now = place(f"lda {r}, [p5], #0x4", A, max(now + 1, end, released if r == "r28" else 0), four + 200)
        ready[r] = now + 7
    place("add r17, r17, #-1", X, end, four - 8)
    place("mov p0, r18", MV, max(three + 118, ready["r18"]), four - 10)
    place("mov p1, r4", MV, three + 119, four - 10)
    place("mov p2, r20", MV, max(load(PARTS - 1)[-1] + 1, ready["r20"]), load(PARTS)[0] - 2)
    place("mov p3, r20", MV, max(store(PARTS - 1)[-1] + 1, ready["r20"]), store(PARTS)[0] - 2)
    acquired = place("acq r26, r27", X, max(three + 118, ready["r26"]), four - 9 - 4)
    signal = place("rel r7, r16", X, acquired + 1, four - 9 - MEET)
    place("acq r6, r27", X, signal + MEET, signal + MEET)
    place(f"movxm ls, #.L{name}0", LNG, end, loop[PARTS] - 8)
    place(f"movxm le, #.L{name}0_end", LNG, end, loop[PARTS] - 8)
    place("add.nc lc, r0, #0x0", MV, end, loop[PARTS] - 8)

    begin = origin + loop[0]
    assert all(row(c) == row(c + period) for c in range(begin, begin + period)), "not periodic"
    first = min(c for c in table if any(job == 2 for _, job in table[c].values()))
    head = [bundle({slot: cell for slot, cell in table.get(c, {}).items() if cell[1] == 2}) for c in range(first, begin)]
    lines = [f'.section .text.{name},"ax",@progbits', f".globl {name}", ".p2align 4", f".type {name},@function", f"{name}:",
             # The constants come first: a mova that writes its register in the cycle in which a loaded value arrives destroys one of them
             "mov r6, r0", "mov r7, r1", "mova r24, #0x0", "mova r25, #0x0", "mova r3, #0x30c", "mova r16, #0x1", "mova r17, #0x4", "mova r0, #0x3", "mova r27, #-0x1",
             "lda r18, [p0], #0x4", "lda r20, [p0], #0x4", "lda r22, [p0], #0x4", "lda r26, [p0], #0x4", "lda r28, [p0], #0x4",
             "mov r4, p1", "mov r5, p2"] + ["nop"] * 4 + [
             "mov p5, p0", "mov p0, r18", "mov p2, r20", "mov p3, r20",
             f"movxm ls, #.L{name}0", f"movxm le, #.L{name}0_end", "acq r26, r27", "add.nc lc, r0, #0x0", "rel r7, r16"] + ["nop"] * (MEET - 1) + ["acq r6, r27", ".p2align 4"] + head
    starts = {origin + loop[n]: n for n in range(PARTS)}
    c = begin
    while c < begin + period:
        if c in starts:
            n = starts[c]
            lines += [f".L{name}{n}:"] + [row(k) for k in range(c, c + PERIOD - 1)] + [f".L{name}{n}_end:", row(c + PERIOD - 1)]
            c += 3 * PERIOD
        else:
            lines.append(row(c))
            c += 1
    lines += ["ret lr"] + ["nop"] * 5 + [f".size {name}, .-{name}"]
    print(f"{name}: parts {gaps[:PARTS]}, {len(lines)} lines, loops {loop}, acquire at {acquired - three} and release at {released - three}, signal at {signal - three} of the last part", file=sys.stderr)
    return lines


if __name__ == "__main__":
    print("\n".join(products("products")))
