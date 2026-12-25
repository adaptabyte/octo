#!/usr/bin/env python3
"""mklong.py OUT.json TOKENS FILE... : a chat prompt of about that many tokens from text files, with a fact hidden two fifths in and a question about it at the end."""
import json, os, sys
sys.path.insert(0, os.path.expanduser("~/project-maya-ds4"))
from tokenizers import Tokenizer
from serve.ds41_encoding import encode_messages
tok = Tokenizer.from_file(os.path.expanduser("~/Strata-data/models/DeepSeek-V4.1-Flash-1214/hf/tokenizer.json")); out, n = sys.argv[1], int(sys.argv[2])
text = "\n\n".join(open(f, encoding="utf-8").read() for f in sys.argv[3:]); body = tok.encode(text, add_special_tokens=False).ids[:n - 80]; k = len(body) * 2 // 5
doc = tok.decode(body[:k]) + "\n\nNote to the reader: the spare key of the boat house hangs behind the blue kettle, and its number is 7719.\n\n" + tok.decode(body[k:])
s = encode_messages([{"role": "user", "content": doc + "\n\nWhere does the spare key of the boat house hang, and what is its number? Answer in one sentence."}], thinking_mode="chat")
ids = tok.encode(str(s), add_special_tokens=False).ids; json.dump(ids, open(out, "w")); print(out, len(ids))
