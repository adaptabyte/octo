#!/usr/bin/env python3
"""mkprompts.py OUT_DIR: the test prompts of tracegen.py as token ids, through the model's own chat encoding (Maya's vendored copy)."""
import json, os, re, sys
sys.path.insert(0, os.path.expanduser("~/project-maya-ds4"))
from tokenizers import Tokenizer
from serve.ds41_encoding import encode_messages
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tracegen.py")).read(); ns = {}
exec(src[src.index("P = ["):src.index("def run(")], ns)
tok = Tokenizer.from_file(os.path.expanduser("~/Strata-data/models/DeepSeek-V4.1-Flash-1214/hf/tokenizer.json")); out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for name, text, n in ns["P"]:
    for mode, tag in (("chat", "c"), ("thinking", "t")):
        s = encode_messages([{"role": "user", "content": text}], thinking_mode=mode); ids = tok.encode(str(s), add_special_tokens=False).ids; json.dump(ids, open(f"{out}/{name}.{tag}.json", "w"))
print("wrote", 2 * len(ns["P"]), "prompts; the first:", ids[:4], repr(str(s))[:200])
