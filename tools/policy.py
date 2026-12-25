# policy.py - (1) distinct experts and misses for windows of W consecutive tokens; (2) can a learned eviction score beat LRU?
import numpy as np, struct, sys
raw = open(sys.argv[1], 'rb').read(); off = 0; wins = []; prev = 1000
while off + 4 <= len(raw):
    tag = struct.unpack_from('<i', raw, off)[0]
    if tag == ord('P'):
        l, n = struct.unpack_from('<ii', raw, off + 4); off += 12 + 4 * n; continue
    if tag != ord('R'): break
    if off + 16 > len(raw): break
    l, T, k = struct.unpack_from('<iii', raw, off + 4); off += 16
    if off + 5 * T * k > len(raw): break
    ids = np.frombuffer(raw, '<i4', T * k, off).reshape(T, k); off += 5 * T * k
    if l >= 40: continue
    if l <= prev: wins.append([T, [None] * 40])
    prev = l; wins[-1][1][l] = ids + l * 384
wins = [w for w in wins if all(x is not None for x in w[1])]
# the decode tokens in order: one [240] row a token
tok = np.array([np.concatenate([x[t] for x in w[1]]) for w in wins if w[0] <= 2 for t in range(w[0])]); print('decode tokens', tok.shape)
N = 15360
def lru(tok, C, W, warm=2000):
    last = np.full(N, -1, np.int64); ptr = np.arange(N); cnt = np.bincount(tok.ravel(), minlength=N); order = np.argsort(-cnt)
    inn = np.zeros(N, bool); inn[order[:C]] = True; last[order[:C]] = -np.arange(C) - 1; miss = dist = n = 0
    for i in range(0, len(tok) - W + 1, W):
        a = np.unique(tok[i:i + W]); m = a[~inn[a]]
        if i >= warm: miss += len(m); dist += len(a); n += 1
        last[a] = i + 1
        if len(m):
            inn[m] = True; c = np.flatnonzero(inn); ev = c[np.argpartition(last[c], len(c) - C - 0)[:len(c) - C]] if len(c) > C else []; inn[ev] = False
    return dist / n, miss / n
print('W: distinct experts, LRU misses per window (5300 slots), per token')
base = None
for W in (1, 2, 3, 4, 5, 6, 8):
    d, m = lru(tok, 5300, W); print(f'  W={W}: {d:6.1f} distinct  {m:5.1f} misses  {m / W:5.1f} a token')
# learned score: decayed counts at several rates + static popularity -> used within the next H tokens?
decs = np.array([0.5, 0.8, 0.92, 0.97, 0.99, 0.997, 0.999]); half = len(tok) // 2
def feats(h, pop): return np.concatenate([np.log1p(h * (1 - decs)[None, :] * 50), pop[:, None]], 1)
pop = np.log1p(np.bincount(tok[:half].ravel(), minlength=N) / half * 100.0)
rng = np.random.default_rng(0); X = []; Y = []; h = np.zeros((N, len(decs))); H = 60
nextuse = np.full((N,), 1 << 30)
use = [[] for _ in range(N)]
for i, r in enumerate(tok):
    for e in r: use[e].append(i)
use = [np.array(u) for u in use]
for i in range(half - H):
    h *= decs; np.add.at(h, tok[i], 1.0)
    if i > 500 and i % 40 == 0:
        s = rng.choice(N, 1500, replace=False); f = feats(h[s], pop[s]); y = np.array([1.0 if (j := np.searchsorted(use[e], i, 'right')) < len(use[e]) and use[e][j] <= i + H else 0.0 for e in s]); X.append(f); Y.append(y)
X = np.concatenate(X); Y = np.concatenate(Y); mu = X.mean(0); sd = X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; w = np.zeros(Z.shape[1])
for _ in range(30):
    p = 1 / (1 + np.exp(-Z @ w)); g = Z.T @ (p - Y) / len(Y) + 1e-4 * w; Hs = (Z * (p * (1 - p))[:, None]).T @ Z / len(Y) + 1e-4 * np.eye(len(w)); w -= np.linalg.solve(Hs, g)
print('weights', np.round(w, 2))
def sim(score_fn, C, start=half, warm=600):
    h = np.zeros((N, len(decs)))
    for i in range(start - 1500, start): h *= decs; np.add.at(h, tok[i], 1.0)
    inn = np.zeros(N, bool); inn[np.argsort(-score_fn(h, None))[:C]] = True; miss = n = 0; last = np.zeros(N)
    for i in range(start, len(tok)):
        h *= decs; np.add.at(h, tok[i], 1.0); last[tok[i]] = i
        a = np.unique(tok[i]); m = a[~inn[a]]
        if i >= start + warm: miss += len(m); n += 1
        if len(m):
            inn[m] = True; c = np.flatnonzero(inn); s = score_fn(h[c], c); s[np.isin(c, a)] = 1e9; ev = c[np.argpartition(s, len(c) - C)[:len(c) - C]]; inn[ev] = False
    return miss / n
lin = lambda h, c: ((feats(h, pop if c is None else pop[c]) - mu) / sd) @ w[:-1]
one = lambda j: (lambda h, c: h[:, j].copy())
for C in (4800, 5300, 5600):
    print(C, 'learned %.2f' % sim(lin, C), 'heat.92 %.2f' % sim(one(2), C), 'heat.97 %.2f' % sim(one(3), C), 'heat.99 %.2f' % sim(one(4), C))
