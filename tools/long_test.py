#!/usr/bin/env python3
"""long_test.py PORT TOKENS,TOKENS,... DIR...: fills the context step by step with real text (the .py, .md, .cpp, .h, .rst and .txt files below the folders), one conversation
that grows.  At every size: how fast the new part was read, whether code words hidden in the first, a middle and the newest part are found, how fast 300 tokens are written."""
import glob, http.client, json, os, random, sys, time
port, sizes, dirs = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")], sys.argv[3:]
rnd = random.Random(5); files = sorted(f for d in dirs for e in ("py", "md", "cpp", "h", "rst", "txt") for f in glob.glob(f"{d}/**/*.{e}", recursive=True) if 2000 < os.path.getsize(f) < 200000); rnd.shuffle(files)
def pieces():
    for f in files: yield f"\n\n=== {os.path.basename(f)}\n" + open(f, encoding="utf-8", errors="replace").read()
src = pieces()
def ask(m, n):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=7200); t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "AIPCmodel8080", "messages": m, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": n, "temperature": 0, "reasoning_effort": "none"}), {"Content-Type": "application/json"}); r = c.getresponse()
    if r.status != 200: raise SystemExit(f"HTTP {r.status}: {r.read()[:300]}")
    text, u, first = "", {}, None
    for line in r:
        if line.startswith(b"data: {"):
            d = json.loads(line[6:]); u = d.get("usage") or u
            for ch in d.get("choices", []): text += ch["delta"].get("content") or ""
            if text and not first: first = time.time()
    end = time.time(); first = first or end; k = u.get("completion_tokens", 0)
    return text, u["prompt_tokens"], first - t0, (k - 1) / max(end - first, 1e-9)
talk, codes, have, per = [], [], 0, 3.6      # per: characters a token, corrected as we go
for size in sizes:
    want, body, n = int((size - have - 1200) * per), [], 0
    while n < want: p = next(src); body.append(p[:want - n]); n += len(body[-1])
    code = str(rnd.randint(10000, 99999)); name = ("amber", "birch", "cobalt", "dune", "elm", "fjord", "garnet", "heron")[len(codes)]; codes.append((name, code)); body.insert(rnd.randrange(len(body) // 4, max(1, 3 * len(body) // 4) + 1), f"\n\nThe code word of the {name} gate is {code}.\n\n"); body = "".join(body)
    asked = [codes[0], codes[len(codes) // 2], codes[-1]]; asked = [c for i, c in enumerate(asked) if c not in asked[:i]]
    talk.append({"role": "user", "content": body + "\n\nWhat are the code words of these gates: " + ", ".join(c[0] for c in asked) + "? Answer with the numbers only, separated by commas."})
    text, tokens, ttft, _ = ask(talk, 60); ok = [c[1] in text for c in asked]; new = tokens - have; per = per * 0.3 + 0.7 * len(body) / max(1, new); have = tokens; talk.append({"role": "assistant", "content": text})
    speeds = [ask(talk + [{"role": "user", "content": q}], 300) for q in ("Write a detailed essay on the history of the printing press.", "Write a complete, well-commented Python implementation of a red-black tree.")]
    print(f"context {tokens:,}: {new:,} new tokens read in {ttft:.1f} s ({new / ttft:.0f} tok/s); code words found {sum(ok)} of {len(ok)}{'' if all(ok) else ' ' + repr(text[:120])}; next turn after {speeds[0][2]:.2f} s; writing {speeds[0][3]:.1f} (essay), {speeds[1][3]:.1f} (code) tok/s", flush=True)
