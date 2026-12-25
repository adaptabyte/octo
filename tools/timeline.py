#!/usr/bin/env python3
"""timeline.py trace.txt [layer]: a window's events on one clock, averaged over the layers (us after the first trunk card's streams are merged)."""
import sys, collections
T = "merge small query blend outa outb merge2 routes plan-seen plan gate down".split(); H = "input rms shared - - - - - plan-seen plan gate down".split()
cpu, gpu, echo = {}, collections.defaultdict(dict), collections.defaultdict(list)
for l in open(sys.argv[1]):
    p = l.split()
    if p[0] == "cpu": cpu[int(p[1])] = [float(x) for x in p[2:]]
    elif p[0] == "gpu": gpu[int(p[1])][int(p[2])] = [float(x) for x in p[3:]]
    elif p[0] == "echo": echo[int(p[1])].append((float(p[2]), float(p[3])))
    elif p[0] == "load": pass
    else: print(l.strip())
ls = [int(sys.argv[2])] if len(sys.argv) > 2 else [l for l in sorted(cpu) if 3 <= l <= 38]
def avg(f): v = [f(l) for l in ls]; return sum(v) / len(v)
base = lambda l: gpu[0][l][6]
print("us after GPU rank 0 finished merge2")
for r in sorted(gpu):
    N = T if r < 4 else H; print("rank", r, "  ".join(f"{n} {avg(lambda l: gpu[r][l][i] - base(l)):.1f}" for i, n in enumerate(N) if n != "-"))
print("cpu   first word %.1f  last word %.1f  plan out %.1f   | next layer's first word %.1f" % (*(avg(lambda l: cpu[l][i] - base(l)) for i in range(3)), avg(lambda l: (cpu[l + 1][0] if l + 1 in cpu else cpu[l][0]) - base(l))))
# round trips card -> RAM -> CPU -> RAM -> card by the time in the layer they started
for r in sorted(echo):
    b = collections.defaultdict(list); starts = [(base(l), l) for l in ls]
    for t, d in echo[r]:
        q = [s for s, l in starts if s - 130 <= t < s + 150]
        if q: b[int((t - q[0]) // 10) * 10].append(d)
    print("rank", r, "round trips, us:", " ".join(f"{k}:{sum(v)/len(v):.1f}/{max(v):.0f}" for k, v in sorted(b.items())))
