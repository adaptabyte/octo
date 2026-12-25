#!/usr/bin/env python3
"""serve_test.py PORT [LONG_PROMPT_TOKENS]: talks to the OpenAI API of a running engine and measures it: short answers, a conversation of several turns,
a long prompt and the turn after it, thinking, a tool call, a request given up half way."""
import http.client, json, sys, time
port = int(sys.argv[1]); long = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
def ask(messages, stop_after=None, quiet=False, **kw):
    body = {"model": "AIPCmodel8080", "messages": messages, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 400, "temperature": 0, **kw}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600); t0 = time.time(); c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}); r = c.getresponse()
    if r.status != 200: print("  HTTP", r.status, r.read()[:400]); return "", "", []
    text = think = ""; first = last = None; n = 0; usage = {}; tools = []
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
        d = json.loads(line[6:]); usage = d.get("usage") or usage
        for ch in d.get("choices", []):
            x = ch["delta"]; t = x.get("content") or ""; k = x.get("reasoning_content") or x.get("reasoning") or ""; text += t; think += k; tools += x.get("tool_calls") or []
            if t or k or x.get("tool_calls"): n += 1; last = time.time(); first = first or last
        if stop_after and n >= stop_after: c.close(); print(f"  given up after {n} pieces"); return text, think, tools
    c.close(); out = usage.get("completion_tokens", 0); cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0); dt = (last or t0) - (first or t0)
    print(f"  prompt {usage.get('prompt_tokens')} ({cached} cached), first word after {(first or t0) - t0:.2f} s, {out} tokens, {out / dt if dt > 0 else 0:.1f} tok/s")
    if not quiet: print("   ", (("[" + think[:160] + "] ") if think else "") + text[:220].replace("\n", " / "), json.dumps(tools)[:200] if tools else "")
    return text, think, tools
off = {"chat_template_kwargs": {"thinking": False}}
print("short"); m = [{"role": "user", "content": "Name three rivers in Europe and one fact about each."}]; a, _, _ = ask(m, **off)
print("next turns"); m += [{"role": "assistant", "content": a}, {"role": "user", "content": "Which of them is the longest?"}]; a, _, _ = ask(m, **off); m += [{"role": "assistant", "content": a}, {"role": "user", "content": "Write a haiku about it."}]; ask(m, **off)
print("thinking"); ask([{"role": "user", "content": "A train leaves at 14:35 and arrives at 17:10. How long does it take? Answer briefly."}])
print("tool call"); ask([{"role": "user", "content": "What is the weather in Sacramento right now?"}], tools=[{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}], **off)
print("long prompt"); src = open(sys.argv[0].rsplit("/", 1)[0] + "/../src/engine.cpp").read() + open(sys.argv[0].rsplit("/", 1)[0] + "/../src/trunk.cu").read(); doc = (src * 4)[:long * 3]; m = [{"role": "system", "content": "You answer in one or two sentences."}, {"role": "user", "content": doc + "\n\nWhat does this program do?"}]; a, _, _ = ask(m, **off)
print("its next turn"); m += [{"role": "assistant", "content": a}, {"role": "user", "content": "Which language is it written in?"}]; ask(m, **off)
print("another conversation, then back"); ask([{"role": "user", "content": "Say hello in five languages."}], **off); m += [{"role": "assistant", "content": "C++ and CUDA."}, {"role": "user", "content": "Name one function in it."}]; ask(m, **off)
print("given up"); ask([{"role": "user", "content": "Write a long story about a lighthouse."}], stop_after=20, **off); ask([{"role": "user", "content": "What is 17 times 23?"}], **off)
print("sampled"); ask([{"role": "user", "content": "Write two sentences about autumn."}], temperature=1.0, top_p=0.95, **off)
print("SERVE_TEST_DONE")
