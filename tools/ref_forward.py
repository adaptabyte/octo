#!/usr/bin/env python3
"""ref_forward.py - DeepSeek-V4.1-Flash's forward pass in plain PyTorch, written after inference/model.py of the release (it is not that code), on the real
weights, layer by layer on one GPU with the experts read as they are picked. Slow and simple on purpose: the engine's kernels are checked against its dumps.

    ref_forward.py --ids ids.json --out DIR [--act ref|f32] [--dump-layers 0,1,2,14,20,24]

--act ref: activations quantized to FP8 before every FP8/FP4 product, as DeepSeek's kernels do;  f32: left in FP32 (what the engine does).
The attention caches round the way the reference's do in both."""
import argparse, json, os, struct, sys, time
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument("--pack", default=os.path.expanduser("~/Strata-data/packs/dsv41-1214-maya")); ap.add_argument("--root", default=os.path.expanduser("~/Strata-data/models/DeepSeek-V4.1-Flash-1214"))
ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True); ap.add_argument("--act", default="f32"); ap.add_argument("--dev", default="cuda:5")
ap.add_argument("--dump-layers", default=""); ap.add_argument("--stats", action="store_true"); ap.add_argument("--guesses", action="store_true", help="what a layer's input says about the routing of the next four layers"); ap.add_argument("--draft", default="", help="positions after which the drafter runs, its next token taken from the ids; needs the pack with the drafter"); ap.add_argument("--max-tokens", type=int, default=0)
a = ap.parse_args(); dev = torch.device(a.dev); torch.set_grad_enabled(False); os.makedirs(a.out, exist_ok=True)
files, T = {}, {}
for l in open(a.pack + "/tensors.txt"):
    p = l.split()
    if p and p[0] == "file": files[int(p[1])] = np.memmap(os.path.join(a.root, p[2]), np.uint8, "r")
    elif p and p[0] == "t": T[p[1]] = (p[2], int(p[3]), int(p[4]), int(p[5]), [int(x) for x in p[6:]])
def raw(n): d, f, o, b, s = T[n]; return files[f][o:o + b]
def ten(n):
    d, f, o, b, s = T[n]; r = np.array(raw(n))
    if d == "F32": return torch.from_numpy(r.view(np.float32).reshape(s)).to(dev)
    if d == "BF16": return torch.from_numpy(r.view(np.int16).reshape(s)).view(torch.bfloat16).to(dev).float()
    raise SystemExit(d)
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=dev)
def expert(n):   # ggml MXFP4 blocks -> FP32
    d, f, o, b, s = T[n]; r = torch.from_numpy(np.array(raw(n))).to(dev).view(s[0], s[1] // 32, 17); sc = torch.exp2(r[..., 0].float() - 127.0); q = r[..., 1:]
    v = torch.cat([FP4[(q & 15).long()], FP4[(q >> 4).long()]], -1); return (v * sc[..., None]).view(s[0], s[1])
def ceil_pow2(x): m, e = torch.frexp(x); return torch.ldexp(torch.ones_like(x), torch.where(m == 0.5, e - 1, e))
def to_e4m3(v):
    av = v.abs(); m, e = torch.frexp(av.clamp_min(2.0 ** -20)); q = torch.ldexp(torch.ones_like(v), torch.clamp(e - 1, min=-6) - 3); return torch.sign(v) * torch.clamp(torch.round(av / q) * q, max=448.0)
def to_e2m1(v):
    av = v.abs(); q = torch.where(av < 2, 0.5, torch.where(av < 4, 1.0, 2.0)); return torch.sign(v) * torch.clamp(torch.round(av / q) * q, max=6.0)
def q8(x, blk=32):
    y = x.unflatten(-1, (-1, blk)); s = ceil_pow2(y.abs().amax(-1, keepdim=True).clamp_min(1e-4) * (1 / 448.0)); return (to_e4m3((y / s).clamp(-448, 448)) * s).flatten(-2)
def q4(x, blk, e4m3):
    y = x.unflatten(-1, (-1, blk)); am = y.abs().amax(-1, keepdim=True)
    s = to_e4m3(am.clamp_min(6 * 2.0 ** -9) / 6.0) if e4m3 else ceil_pow2(am.clamp_min(6 * 2.0 ** -126) * (1 / 6.0))
    return (to_e2m1((y / s).clamp(-6, 6)) * s).flatten(-2)
bf = lambda x: x.bfloat16().float()
act = (lambda x: q8(bf(x))) if a.act == "ref" else (lambda x: x)
rnd = bf if a.act == "ref" else (lambda x: x)
def lin(x, w): return act(x) @ w.T
def rms(x, w=None): y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-20); return y if w is None else y * w
def freqs(n, base, yarn):
    d = 64; f = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    if yarn:
        import math
        cd = lambda r: d * math.log(65536 / (r * 2 * math.pi)) / (2 * math.log(base)); lo = max(math.floor(cd(32)), 0); hi = min(math.ceil(cd(1)), d - 1)
        sm = 1 - ((torch.arange(d // 2, dtype=torch.float32) - lo) / max(hi - lo, 1e-3)).clamp(0, 1); f = f / 16 * (1 - sm) + f * sm
    g = torch.outer(torch.arange(n), f); return torch.polar(torch.ones_like(g), g).to(dev)
def rope(x, f, inv=False):   # rotates the last 64 of x [.., n, (h), d]
    t = torch.view_as_complex(x[..., -64:].contiguous().unflatten(-1, (-1, 2))); f = f.conj() if inv else f; f = f if x.ndim == 2 else f[:, None, :]
    return torch.cat([x[..., :-64], torch.view_as_real(t * f).flatten(-2)], -1)
ids = json.load(open(a.ids)); ids = ids[:a.max_tokens] if a.max_tokens else ids; n = len(ids); print("tokens", n)
EB = open(a.pack + "/engram.bin", "rb").read(); vocab, nl, ng, nh, hd, pad = struct.unpack("<6i", EB[4:28]); o = 28
tmap = np.frombuffer(EB, "<i4", vocab, o); o += 4 * vocab; mult = np.frombuffer(EB, "<i8", nl * ng, o).reshape(nl, ng); o += 8 * nl * ng
cols = (ng - 1) * nh; primes = np.frombuffer(EB, "<i8", nl * cols, o).reshape(nl, cols); o += 8 * nl * cols; offs = np.frombuffer(EB, "<i8", nl * cols, o).reshape(nl, cols)
def engram_rows(k):
    c = tmap[np.array(ids)].astype(np.int64); H = np.zeros((n, cols), np.int64)
    for t in range(n):
        roll = c[t] * mult[k, 0]
        for i in range(1, ng):
            roll ^= (c[t - i] if t - i >= 0 else pad) * mult[k, i]
            H[t, (i - 1) * nh:i * nh] = roll % primes[k, (i - 1) * nh:i * nh] + offs[k, (i - 1) * nh:i * nh]
    return H
E4 = np.zeros(256, np.float32)
for c in range(256):
    e, m = (c >> 3) & 15, c & 7; v = (m / 8.) * 2. ** -6 if e == 0 else (1 + m / 8.) * 2. ** (e - 7); E4[c] = -v if c >> 7 else v
def engram_embed(il, k):
    H = engram_rows(k); w = raw(f"layers.{il}.engram.embed.weight").reshape(-1, 256); s = raw(f"layers.{il}.engram.embed.scale").reshape(-1, 8)
    v = E4[w[H.ravel()]].reshape(-1, 8, 32) * np.exp2(s[H.ravel()].astype(np.float32) - 127.0)[..., None]; return torch.from_numpy(v.reshape(n, cols * 256).astype(np.float32)).to(dev), H
def stat(tag, il, x, w=None):   # sizes of what the engine sends as FP16: a token's rms (median, largest), the largest value after the weight
    if a.stats: r = x.square().mean(-1).sqrt(); print(f"STAT {tag} {il} rms {r.median().item():.4g} {r.min().item():.4g} {r.max().item():.4g} max {((x if w is None else x * w).abs().max()).item():.4g} {((x if w is None else x * w).abs()[1:].max()).item():.4g}")
ratio = [0, 0] + [2] * 18 + [1] * 20; kvsrc = [2, 8, 14, 20]; ixsrc = [2, 8, 14, 20, 24, 28, 32, 36]; dl = set(int(x) for x in a.dump_layers.split(",") if x)
def dump(name, x): np.save(f"{a.out}/{name}.npy", x.detach().float().cpu().numpy() if torch.is_tensor(x) else x)
f_plain, f_comp = freqs(n, 10000.0, False), freqs(n, 160000.0, True)
def mixes(h, il, side):
    m = (h.flatten(1) @ ten(f"layers.{il}.hc_{side}_fn").T) * torch.rsqrt(h.flatten(1).square().mean(-1, keepdim=True) + 1e-20); sc, b = ten(f"layers.{il}.hc_{side}_scale"), ten(f"layers.{il}.hc_{side}_base"); eps = 1e-6
    pre = torch.sigmoid(m[:, :4] * sc[0] + b[:4]) + eps; post = 2 * torch.sigmoid(m[:, 4:8] * sc[1] + b[4:8]); c = (m[:, 8:] * sc[2] + b[8:]).view(-1, 4, 4)
    c = c.softmax(-1) + eps; c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(19): c = c / (c.sum(-1, keepdim=True) + eps); c = c / (c.sum(-2, keepdim=True) + eps)
    return pre, post, c
def hcpost(y, h, post, comb): return post[..., None] * y[:, None, :] + torch.einsum("nkj,nkd->njd", comb, h)
h = ten("embed.weight")[torch.tensor(ids, device=dev)][:, None, :].repeat(1, 4, 1); pre = torch.zeros(n, 4, device=dev); pre[:, 0] = 1; ck = ik = topk = cand = None; t0 = time.time(); picks = []; eg = {1: 0, 14: 1}; taps = []; guess = {}
for il in range(40):
    L = f"layers.{il}."; r = ratio[il]
    if il in eg:
        rows, H = engram_embed(il, eg[il]); stat("eg", il, rows); kv = lin(rows, ten(L + "engram.wkv.weight")); key = kv[:, :20480].view(n, 4, 5120); val = kv[:, 20480:]; w = ten(L + "engram.gate.weight")
        rstd = torch.rsqrt(h.square().mean(-1) + 1e-20) * torch.rsqrt(key.square().mean(-1) + 1e-20); dot = (h * w * key).sum(-1) * rstd * 5120 ** -0.5; g = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        h = rnd(h + g[..., None] * val[:, None, :]); dump(f"l{il}_engram_ids", H); dump(f"l{il}_engram_gate", g)
        if il in dl: dump(f"l{il}_engram_h", h)
    if il in (37, 38, 39): taps.append(h.mean(1))
    apre, apost, acomb = mixes(h, il, "attn"); stat("xa", il, (pre[..., None] * h).sum(1), ten(L + "attn_norm.weight")); x = rnd(rms(rnd((pre[..., None] * h).sum(1)), ten(L + "attn_norm.weight")))
    A = L + "attn."; fr = f_comp if r else f_plain; qr = rnd(rms(rnd(lin(x, ten(A + "wq_a.weight"))), ten(A + "q_norm.weight"))); q = rope(rnd(lin(qr, ten(A + "wq_b.weight"))).view(n, 64, 512), fr)
    k = q8(bf(rope(rnd(rms(rnd(lin(x, ten(A + "wkv.weight"))), ten(A + "kv_norm.weight"))), fr)))
    if il in kvsrc:
        z = x @ ten(A + "compressor.wkv.weight").T
        if r > 1:
            g = x @ ten(A + "compressor.wgate.weight").T; m = n // r; z = (z[:m * r].view(m, r, 512) * g[:m * r].view(m, r, 512).softmax(1)).sum(1)
        lat = bf(rms(bf(z), ten(A + "compressor.norm.weight"))); pos = torch.arange(0, lat.shape[0] * r, r, device=dev)
        ik = q4(bf(rope(rms(lat @ ten(A + "indexer.wk.weight").T, ten(A + "indexer.k_norm.weight")), fr[pos])), 32, False); ck = q4(bf(rope(lat, fr[pos])), 16, True)
        if il in dl: dump(f"l{il}_comp_kv", ck); dump(f"l{il}_index_k", ik)
    vis = None
    if r:
        nc = ck.shape[0]; lens = (torch.arange(1, n + 1, device=dev) // r)[:, None]; seen = torch.arange(nc, device=dev)[None] < lens
        if il in ixsrc:
            iq = q4(bf(rope(lin(qr, ten(A + "indexer.wq_b.weight")).view(n, 32, 128), fr)), 32, False); w = x @ ten(A + "indexer.weights_proj.weight").T * (128 ** -0.5 * 32 ** -0.5)
            sc = (torch.einsum("nhd,td->nht", iq, ik).relu() * w[..., None]).sum(1).masked_fill(~seen, -torch.inf)
            if il > 20: sc = sc.masked_fill(~cand, -torch.inf)
            if il == 20:
                pad8 = -nc % 8; b = torch.nn.functional.pad(sc, (0, pad8), value=-torch.inf).view(n, -1, 8).amax(-1); last = (lens - 1) // 8; b = b.masked_fill(torch.arange(b.shape[1], device=dev)[None] == last, torch.inf)
                tp = b.topk(min(2048, b.shape[1]), -1); cand = torch.zeros_like(b, dtype=torch.bool).scatter_(-1, tp.indices, tp.values > -torch.inf).repeat_interleave(8, -1)[:, :nc]
            kk = min(512, nc); ix = sc.topk(kk, -1).indices; topk = torch.zeros(n, nc, dtype=torch.bool, device=dev).scatter_(1, ix, True) & seen
            if il in dl: dump(f"l{il}_topk", topk.float())
        vis = topk
    win = (torch.arange(n, device=dev)[None] <= torch.arange(n, device=dev)[:, None]) & (torch.arange(n, device=dev)[None] > torch.arange(n, device=dev)[:, None] - 128)
    K = k if vis is None else torch.cat([k, ck], 0); M = win if vis is None else torch.cat([win, vis], 1)
    s = torch.einsum("nhd,td->nht", q, K) * 512 ** -0.5; s = s.masked_fill(~M[:, None, :], -torch.inf); sink = ten(A + "attn_sink")[None, :, None]; p = torch.cat([s, sink.expand(n, 64, 1)], -1).softmax(-1)[..., :-1]
    o_ = rope(torch.einsum("nht,td->nhd", p, K), fr, True).reshape(n, 8, 4096); o_ = act(o_); z = torch.stack([o_[:, g] @ ten(A + f"wo_a.slice.{g}.weight").T for g in range(8)], 1).flatten(1); y = lin(rnd(z), ten(A + "wo_b.weight"))
    h2 = rnd(hcpost(y, h, apost, acomb))
    if il in dl: dump(f"l{il}_h_in", h); dump(f"l{il}_x_attn", x); dump(f"l{il}_qr", qr); dump(f"l{il}_kv", k); dump(f"l{il}_attn_out", y); dump(f"l{il}_h_mid", h2); dump(f"l{il}_attn_coef", torch.cat([apre, apost, acomb.flatten(1)], 1)); dump(f"l{il}_q", q); dump(f"l{il}_o", o_)
    fpre, fpost, fcomb = mixes(h2, il, "ffn"); stat("xf", il, (apre[..., None] * h2).sum(1), ten(L + "ffn_norm.weight")); stat("q", il, q.flatten(1)); stat("z", il, z); stat("ya", il, y); x = rnd(rms(rnd((apre[..., None] * h2).sum(1)), ten(L + "ffn_norm.weight")))
    lg = x @ ten(L + "ffn.gate.weight").T; sc = torch.nn.functional.softplus(lg).sqrt(); idx = (sc + ten(L + "ffn.gate.bias")).topk(6, -1).indices; wt = sc.gather(1, idx); wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * 1.5; picks.append(idx.cpu().numpy())
    if a.guesses:
        for d in range(1, 5):
            if il + d < 40: g = torch.nn.functional.softplus(x @ ten(f"layers.{il + d}.ffn.gate.weight").T).sqrt() + ten(f"layers.{il + d}.ffn.gate.bias"); v, i = g.topk(16, -1); guess[(il, d)] = (i.cpu().numpy().astype(np.int16), v.cpu().numpy())
    y = torch.zeros(n, 5120, device=dev)
    def ffn(x_, w1, w2, w3, wt_=None):
        g = rnd(lin(x_, w1)).clamp(max=10.0); u = rnd(lin(x_, w3)).clamp(-10, 10); t = torch.nn.functional.silu(g) * u; t = t if wt_ is None else t * wt_; return rnd(lin(rnd(t), w2))
    for e in torch.unique(idx).tolist():
        rr, cc = torch.where(idx == e); E = L + f"ffn.experts.{e}."; y[rr] += ffn(x[rr], expert(E + "w1.weight"), expert(E + "w2.weight"), expert(E + "w3.weight"), wt[rr, cc, None])
    if il in dl: dump(f"l{il}_x_ffn", x); dump(f"l{il}_router", lg); dump(f"l{il}_route_w", wt); dump(f"l{il}_moe_routed", y)
    S = L + "ffn.shared_experts."; y = y + ffn(x, ten(S + "w1.weight"), ten(S + "w2.weight"), ten(S + "w3.weight")); h = rnd(hcpost(y, h2, fpost, fcomb)); pre = fpre
    if il in dl: dump(f"l{il}_moe_out", y); dump(f"l{il}_h_out", h)
    print(f"layer {il} |h| {h.norm().item():.4f} {time.time() - t0:.0f}s", flush=True)
stat("xh", 40, (pre[..., None] * h).sum(1), ten("norm.weight")); x = rnd(rms(rnd((pre[..., None] * h).sum(1)), ten("norm.weight"))); lg = x @ ten("head.weight").T; dump("final_x", x); dump("logits", lg); dump("picks", np.stack(picks)); (np.savez(f"{a.out}/guesses.npz", **{f"i{l}_{d}": v[0] for (l, d), v in guess.items()}, **{f"s{l}_{d}": v[1] for (l, d), v in guess.items()}) if a.guesses else None); dump("taps", torch.cat(taps, -1)); json.dump(ids, open(a.out + "/ids.json", "w"))
lp = lg.log_softmax(-1); nxt = lg.argmax(-1); nll = -lp[torch.arange(n - 1), torch.tensor(ids[1:], device=dev)]; print("argmax", nxt.tolist()); print("mean nll %.4f ppl %.3f" % (nll.mean(), nll.mean().exp())); 
if a.draft:   # the drafter: three layers of the same make over a block of five tokens, whose attention also sees rows made from the streams that enter layers 37 to 39
    def mixes_of(h, P, side):
        m = (h.flatten(1) @ ten(P + f"hc_{side}_fn").T) * torch.rsqrt(h.flatten(1).square().mean(-1, keepdim=True) + 1e-20); sc, b = ten(P + f"hc_{side}_scale"), ten(P + f"hc_{side}_base"); eps = 1e-6
        pre = torch.sigmoid(m[:, :4] * sc[0] + b[:4]) + eps; post = 2 * torch.sigmoid(m[:, 4:8] * sc[1] + b[4:8]); c = (m[:, 8:] * sc[2] + b[8:]).view(-1, 4, 4); c = c.softmax(-1) + eps; c = c / (c.sum(-2, keepdim=True) + eps)
        for _ in range(19): c = c / (c.sum(-1, keepdim=True) + eps); c = c / (c.sum(-2, keepdim=True) + eps)
        return pre, post, c
    mx = rms(lin(torch.cat(taps, -1), ten("mtp.0.main_proj.weight")), ten("mtp.0.main_norm.weight")); ctx = [q8(bf(rope(rms(lin(mx, ten(f"mtp.{k}.attn.wkv.weight")), ten(f"mtp.{k}.attn.kv_norm.weight")), f_plain))) for k in range(3)]; f_long = freqs(n + 8, 10000.0, False); emb = raw("embed.weight").reshape(-1, 10240)
    for i in [int(v) for v in a.draft.split(",")]:
        t = [ids[i + 1]] + [128799] * 4; h = torch.stack([torch.from_numpy(np.array(emb[v]).view(np.int16)).view(torch.bfloat16).float() for v in t]).to(dev)[:, None, :].repeat(1, 4, 1); pre = torch.zeros(5, 4, device=dev); pre[:, 0] = 1; fr = f_long[i + 1:i + 6]
        for k in range(3):
            P = f"mtp.{k}."; A = P + "attn."; apre, apost, acomb = mixes_of(h, P, "attn"); stat("da", k, (pre[..., None] * h).sum(1), ten(P + "attn_norm.weight")); x = rms((pre[..., None] * h).sum(1), ten(P + "attn_norm.weight")); qr = rms(lin(x, ten(A + "wq_a.weight")), ten(A + "q_norm.weight")); q = rope(lin(qr, ten(A + "wq_b.weight")).view(5, 64, 512), fr)
            K = torch.cat([ctx[k][max(0, i - 127):i + 1], q8(bf(rope(rms(lin(x, ten(A + "wkv.weight")), ten(A + "kv_norm.weight")), fr)))], 0); s = torch.einsum("nhd,td->nht", q, K) * 512 ** -0.5; p = torch.cat([s, ten(A + "attn_sink")[None, :, None].expand(5, 64, 1)], -1).softmax(-1)[..., :-1]
            o_ = rope(torch.einsum("nht,td->nhd", p, K), fr, True).reshape(5, 8, 4096); z = torch.stack([o_[:, g] @ ten(A + f"wo_a.slice.{g}.weight").T for g in range(8)], 1).flatten(1); y = lin(z, ten(A + "wo_b.weight")); h2 = hcpost(y, h, apost, acomb)
            fpre, fpost, fcomb = mixes_of(h2, P, "ffn"); stat("df", k, (apre[..., None] * h2).sum(1), ten(P + "ffn_norm.weight")); x = rms((apre[..., None] * h2).sum(1), ten(P + "ffn_norm.weight")); sc = torch.nn.functional.softplus(x @ ten(P + "ffn.gate.weight").T).sqrt(); idx = (sc + ten(P + "ffn.gate.bias")).topk(3, -1).indices; wt = sc.gather(1, idx); wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * 1.5; y = torch.zeros(5, 5120, device=dev)
            for e in torch.unique(idx).tolist(): rr, cc = torch.where(idx == e); E = P + f"ffn.experts.{e}."; y[rr] += ffn(x[rr], expert(E + "w1.weight"), expert(E + "w2.weight"), expert(E + "w3.weight"), wt[rr, cc, None])
            S = P + "ffn.shared_experts."; y = y + ffn(x, ten(S + "w1.weight"), ten(S + "w2.weight"), ten(S + "w3.weight")); h = hcpost(y, h2, fpost, fcomb); pre = fpre
        x = (pre[..., None] * h).sum(1); stat("dh", 3, x, ten("mtp.2.norm.weight")); lg = rms(x, ten("mtp.2.norm.weight")) @ ten("head.weight").T; dump(f"draft{i}_logits", lg); cf = (x @ ten("mtp.2.confidence_head.proj.weight")[0, :5120]); dump(f"draft{i}_conf", cf)
        me, mh, cp = ten("mtp.2.markov_head.embed.weight"), ten("mtp.2.markov_head.head.weight"), ten("mtp.2.confidence_head.proj.weight")[0, 5120:]; out, prev, conf = [], ids[i + 1], []
        for j in range(5): conf.append(torch.sigmoid(cf[j] + me[prev] @ cp).item()); prev = int((lg[j] + mh @ me[prev]).argmax()); out.append(prev)
        print("draft after", i, "tokens", out, "truth", ids[i + 2:i + 7], "confidence", " ".join(f"{c:.2f}" for c in conf), flush=True)
print("REF_DONE")
