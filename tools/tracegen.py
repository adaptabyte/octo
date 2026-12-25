#!/usr/bin/env python3
"""Runs a varied set of prompts against the loaded model so the engine's routing trace covers real use. Prints speed per prompt."""
import json, time, urllib.request, sys
URL = "http://127.0.0.1:8080/v1/chat/completions"
P = [
 ("chat", "My sourdough keeps coming out dense and gummy in the middle. I use 75% hydration, bulk ferment 4 hours at 68F, bake at 450F for 35 minutes. What should I change first, and why?", 500),
 ("code-py", "Write a Python module implementing an LRU cache with TTL support, thread safety, and per-key locks so concurrent misses for the same key only compute once. Include type hints, docstrings and unit tests.", 900),
 ("math", "Find all integer solutions (x, y) with x^2 - 7y^2 = 1 and 0 < x < 100000. Explain the method (Pell's equation, fundamental solution, recurrence) and list the solutions.", 800),
 ("story", "Write the opening scene of a mystery novel set in a lighthouse in Maine in 1923. Focus on atmosphere and one strange detail that will matter later.", 600),
 ("cpp", "Implement a lock-free single-producer single-consumer ring buffer in C++20 with cache-line padding. Explain the memory ordering choices for each atomic operation.", 800),
 ("zh", "请用中文解释一下什么是混合专家模型（MoE），它和普通的大型语言模型有什么区别？在推理时有哪些工程上的挑战？", 500),
 ("agent", "You are a coding agent. The repository has files: server.py (Flask app), db.py (SQLite helpers), tests/test_api.py. The test test_create_user fails with 'sqlite3.OperationalError: no such table: users'. Think step by step about what to inspect, then write the shell commands you would run and the patch you would make.", 800),
 ("json", "Return only a JSON array of 12 objects describing fictional employees with keys id, name, title, department, start_date, salary, skills (array of 3), manager_id.", 700),
 ("history", "Compare the causes of the fall of the Western Roman Empire according to Gibbon, Pirenne, and Peter Heather. Where do they disagree the most?", 600),
 ("sql", "Given tables orders(id, customer_id, created_at, total) and customers(id, name, region), write a Postgres query for the month over month revenue growth per region for the last 12 months, including regions with zero orders. Explain the window functions.", 600),
 ("es", "Escribe un correo formal en español para solicitar una prórroga de dos semanas en la entrega de un proyecto de consultoría, explicando los motivos y proponiendo un plan.", 350),
 ("med", "Explain how SGLT2 inhibitors reduce heart failure hospitalizations. Cover the leading mechanistic hypotheses and what trial evidence supports each.", 600),
 ("rust", "Write a small command line tool in Rust that watches a directory and prints a unified diff whenever a text file changes. Use the notify and similar crates.", 800),
 ("logic", "Five people, Ana, Ben, Cal, Dee and Eli, sit in a row. Ana is not at either end. Ben is somewhere to the left of Dee. Cal sits next to Eli. Dee is not next to Ana. How many arrangements are possible? Work through it carefully.", 900),
 ("web", "Create a single-file HTML page with a responsive pricing table (three tiers), dark mode toggle, and accessible markup. No frameworks.", 1100),
 ("legal", "Summarise the difference between a revocable living trust and a will in California for someone with a house and two adult children. Mention probate thresholds and common mistakes.", 500),
 ("ja", "日本の江戸時代の町人文化について、浮世絵・歌舞伎・出版の三つの観点から説明してください。", 500),
 ("physics", "Derive the Schwarzschild radius from the Schwarzschild metric and explain why the singularity there is only a coordinate singularity. Use Kruskal coordinates in the explanation.", 800),
 ("bash", "Write a bash script that takes nightly incremental backups with rsync and hard links, keeps 7 daily and 4 weekly copies, and emails a summary on failure.", 700),
 ("chat2", "I have a job interview tomorrow for a data analyst role at a hospital. Give me the five questions they are most likely to ask and a strong way to answer each.", 600),
 ("cuda", "Explain how to implement a fast matrix-vector product for 4-bit block-scaled weights on an NVIDIA GPU in CUDA. Discuss memory coalescing, dp4a, and reduction order. Give a kernel sketch.", 900),
 ("poem", "Write a sonnet about a GPU cluster going to sleep at night, then critique your own meter line by line.", 500),
]
def run(name, text, n, effort):
    body = {"model": "AIPCmodel8080", "messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0.7, "stream": True,
            "stream_options": {"include_usage": True}}
    if effort is not None: body["reasoning_effort"] = effort
    t0 = time.time(); first = None; usage = None; nchunk = 0
    r = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=900) as f:
        for l in f:
            if not l.startswith(b"data: ") or l.strip() == b"data: [DONE]": continue
            d = json.loads(l[6:])
            if d.get("usage"): usage = d["usage"]
            if d.get("choices") and any(d["choices"][0].get("delta", {}).get(k) for k in ("content", "reasoning_content", "reasoning")):
                nchunk += 1
                if first is None: first = time.time()
    t1 = time.time()
    g = (usage or {}).get("completion_tokens", nchunk)
    print(f"{name:8s} prompt {(usage or {}).get('prompt_tokens')} gen {g} ttft {first - t0:.2f}s dec {(g - 1) / max(1e-6, t1 - first):.2f} tok/s", flush=True)
for i, (name, text, n) in enumerate(P):
    try: run(name, text, n, "high" if i % 3 == 1 else "none")
    except Exception as e: print(name, "ERR", e, flush=True)
print("TRACEGEN_DONE", flush=True)
