import json, os, sys
from tokenizers import Tokenizer
t = Tokenizer.from_file(os.path.expanduser("~/Strata-data/models/DeepSeek-V4.1-Flash-1214/hf/tokenizer.json"))
A = "The lighthouse keeper wrote in his log every night, even when nothing happened. On the third of November he wrote that the sea had gone quiet, and that the gulls would not land on the rocks. In the morning the supply boat found the lamp still burning"
B = "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n\ndef test_fibonacci():\n    assert fibonacci(10) == 55\n"
for n, s in (("a", A), ("b", B)): ids = [0] + t.encode(s, add_special_tokens=False).ids; json.dump(ids, open(f"ids_{n}.json", "w")); print(n, len(ids), ids[:12])
