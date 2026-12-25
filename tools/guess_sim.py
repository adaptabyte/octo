#!/usr/bin/env python3
"""guess_sim.py REF_DIR PROFILE: replays a text's routing against the expert cache with guesses fetched ahead over the one bus, to choose a policy.
Times in us: a layer without waiting, an expert's upload, how long after the routing its data are needed."""
import json, sys, heapq
import numpy as np
R = sys.argv[1]; prof = np.fromfile(sys.argv[2], np.uint32)[:15360]
P = np.load(R + "/picks.npy"); G = np.load(R + "/guesses.npz"); ids = json.load(open(R + "/ids.json")); n = P.shape[1]
order = np.argsort(-prof.astype(np.int64), kind="stable")
# how often the r-th guess d layers ahead is right, and for experts that are not at hand
for d in range(1, 5):
    hit = np.zeros(16); tot = 0
    for l in range(40 - d):
        g = G[f"i{l}_{d}"]; a = P[l + d]
        hit += (g[:, :, None] == a[:, None, :]).any(-1).sum(0); tot += n
    print(f"{d} ahead, right by rank:", " ".join(f"{100 * h / tot:.0f}" for h in hit), f"| of the six picks {hit[:6].sum() / tot / 6 * 100:.0f}% are among the first six guesses, {hit[:8].sum() / tot / 6 * 100:.0f}% among eight, {hit.sum() / tot / 6 * 100:.0f}% among sixteen")
def run(C=5176, W=1, U=240., Tl=190., slack=45., depth=1, ranks=(6, 0, 0, 0), cold=True, table=0, warm=200, draft=2000.):
    """ranks[d-1]: how many guesses to take d layers ahead; cold: an unused guess goes first; table: experts a token had last time, fetched while the drafter runs"""
    stamp = {}; t = 0
    for i, e in enumerate(order[:C][::-1]): stamp[int(e)] = i - C      # oldest first
    import collections
    lru = collections.OrderedDict((e, None) for e in stamp); guessed = {}; seen = {}; clock = 0.; busy = 0.; arrive = {}; demand = 0; loads = 0; used = 0; wasted = 0; stall = 0.; start = None; nwin = 0; late = 0
    def load(e, now, front):
        nonlocal busy, loads
        while len(lru) >= C: v, _ = lru.popitem(last=False); guessed.pop(v, None); arrive.pop(v, None)
        busy = max(busy, now) + U; arrive[e] = busy; loads += 1; lru[e] = None
        if front: guessed[e] = True
    q = []
    for w0 in range(0, n - W + 1, W):
        if w0 >= warm and start is None: start = clock; demand = loads = used = 0; stall = 0.; nwin = 0; late = 0
        nwin += 1; q = []
        if draft: 
            if table:
                for w in range(W):
                    for l in range(40):
                        for e in seen.get(ids[w0 + w], {}).get(l, ()): q.append((l, 0, l * 384 + e))
            # the drafter runs: the bus is free for guesses
            end = clock + draft; q.sort(); 
            while q and max(busy, clock) + U <= end:
                _, _, e = q.pop(0)
                if e not in lru: load(e, clock, True)
            clock = end; q = []
        for l in range(40):
            need = set(int(e) + l * 384 for w in range(W) for e in P[l, w0 + w]); done = clock
            for e in need:
                if e in lru:
                    lru.move_to_end(e)
                    if guessed.pop(e, None): used += 1
                    if arrive.get(e, 0) > clock + slack: late += 1
                    done = max(done, arrive.get(e, 0))
                else: demand += 1; load(e, clock, False); done = max(done, arrive[e])
            s = max(0., done - clock - slack); stall += s; tn = clock + Tl + s
            # guesses: nearest layer first, as many as the bus can bring before the next routing
            cand = []
            for d in range(1, depth + 1):
                if l + d < 40 and ranks[d - 1]:
                    g = G[f"i{l}_{d}"]
                    for r in range(ranks[d - 1]):
                        for w in range(W): cand.append((d, r, (l + d) * 384 + int(g[w0 + w, r])))
            cand.sort()
            for d, r, e in cand:
                if e in lru: continue
                if max(busy, clock) > clock + d * Tl: continue       # the bus is behind: it would come too late
                load(e, clock, True)
                if cold: lru.move_to_end(e, last=False) if False else None
            clock = tn
    k = nwin * W; dt = clock - start
    return dt / nwin / 1e3, demand / nwin, loads / nwin, used / nwin, late / nwin, stall / nwin / 1e3
if len(sys.argv) > 3:
    for W in (1, 2):
        for U in (240., 150.):
            print(f"W {W}, upload {U:.0f} us: window ms, misses seen at routing, loads, guesses used, late, stall ms")
            for name, kw in (("no guesses", dict(depth=0)), ("1 ahead: 3", dict(depth=1, ranks=(3, 0, 0, 0))), ("1 ahead: 6", dict(depth=1, ranks=(6, 0, 0, 0))), ("1 ahead: 8", dict(depth=1, ranks=(8, 0, 0, 0))), ("2 ahead: 6 3", dict(depth=2, ranks=(6, 3, 0, 0))), ("2 ahead: 6 6", dict(depth=2, ranks=(6, 6, 0, 0))), ("3 ahead: 6 5 3", dict(depth=3, ranks=(6, 5, 3, 0))), ("4 ahead: 6 5 4 3", dict(depth=4, ranks=(6, 5, 4, 3)))):
                print(f"  {name:18s}", " ".join(f"{x:7.2f}" for x in run(W=W, U=U, **kw)), flush=True)
