#!/usr/bin/env python3
"""soak.py PORT MINUTES [SEED]: many requests of every kind, one after the other, with answers that can be checked: sums, facts hidden in long texts, follow-ups,
branches of old conversations, requests given up at any moment.  Says what was wrong, and how fast it went."""
import glob, http.client, json, os, random, sys, time
port, end, rnd = int(sys.argv[1]), time.time() + float(sys.argv[2]) * 60, random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
src = "\n".join(open(p, encoding="utf-8", errors="replace").read() for p in sorted(glob.glob(os.path.expanduser("~/project-maya-ds4/*.md")) + glob.glob(os.path.expanduser("~/project-maya-ds4/serve/*.py"))))
def ask(m, n=120, temp=0.0, quit_after=None, **kw):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=400); t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "AIPCmodel8080", "messages": m, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": n, "temperature": temp, "reasoning_effort": "none", **kw}), {"Content-Type": "application/json"}); r = c.getresponse()
    if r.status != 200: return None, r.read()[:200], 0, 0, 0
    text, u, k, first = "", {}, 0, None
    for line in r:
        if line.startswith(b"data: {"):
            d = json.loads(line[6:]); u = d.get("usage") or u
            for ch in d.get("choices", []): text += ch["delta"].get("content") or ""
            if text and not first: first = time.time()
            k += 1
            if quit_after is not None and k > quit_after: c.close(); return text, "quit", 0, 0, 0
    c.close(); return text, u, (first or time.time()) - t0, u.get("completion_tokens", 0), time.time() - (first or time.time())
bad, done, toks, secs, talks, read, wait = [], 0, 0, 0.0, [], 0, 0.0
while time.time() < end:
    kind = rnd.choice(["sum", "sum", "needle", "needle", "follow", "follow", "branch", "quit", "write", "bias"]); want = None; m = None
    if kind == "sum": a, b = rnd.randint(100, 999), rnd.randint(100, 999); m = [{"role": "user", "content": f"What is {a} + {b}? Answer with the number only."}]; want = str(a + b)
    elif kind == "needle":
        n = int(10 ** rnd.uniform(2.3, 4.9)); at = rnd.randrange(0, max(1, len(src) - n)); body = src[at:at + n]; k = rnd.randrange(0, len(body)); code = str(rnd.randint(10000, 99999))
        m = [{"role": "user", "content": body[:k] + f"\n\nThe code word for the garden gate is {code}.\n\n" + body[k:] + "\n\nWhat is the code word for the garden gate? Answer with the number only."}]; want = code
    elif kind in ("follow", "branch") and talks:
        t = rnd.choice(talks); cut = len(t) if kind == "follow" else rnd.randrange(2, len(t) + 1, 2); a = rnd.randint(11, 99); m = t[:cut] + [{"role": "user", "content": f"Now something else: what is {a} times 2? Answer with the number only."}]; want = str(2 * a)
    elif kind == "quit": ask([{"role": "user", "content": src[:rnd.randint(50, 30000)] + "\n\nSummarize this."}], 200, quit_after=rnd.randint(0, 40)); done += 1; continue
    elif kind == "write": m = [{"role": "user", "content": rnd.choice(["Write a short story about a clock.", "Explain how rain forms.", "Write a Python function that sorts a list of words by length.", "List ten vegetables with their colors as JSON."])}]
    elif kind == "bias": m = [{"role": "user", "content": "Say yes or no: is the sky blue?"}]
    if m is None: continue
    text, u, ttft, out, dt = ask(m, 300 if kind == "write" else 40, temp=1.0 if kind == "write" else 0.0, **({"presence_penalty": 0.5, "top_p": 0.9} if kind == "write" and rnd.random() < 0.5 else {}))
    done += 1
    if text is None: bad.append((kind, u)); print("BAD", kind, u, flush=True); continue
    if want and want not in text.replace(",", ""): bad.append((kind, want, text[:80], u.get("prompt_tokens"))); print("WRONG", kind, want, repr(text[:80]), u.get("prompt_tokens"), flush=True)
    if out > 50: toks += out; secs += dt
    if u.get("prompt_tokens", 0) > 1000 and not (u.get("prompt_tokens_details") or {}).get("cached_tokens"): read += u["prompt_tokens"]; wait += ttft
    talks.append(m + [{"role": "assistant", "content": text}]); talks = talks[-12:]
print(f"SOAK: {done} requests, {len(bad)} wrong; writing {toks / max(secs, 1e-9):.1f} tok/s; reading new long prompts {read / max(wait, 1e-9):.0f} tok/s")
