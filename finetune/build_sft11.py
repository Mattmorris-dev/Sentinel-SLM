#!/usr/bin/env python3
"""build_sft11.py — round-11 data: tested Python answers plus a refresher of earlier skills.

  python3 finetune/build_sft11.py OCI.parquet EARLIER_train.jsonl BENCH.json OUT_DIR [N_CODE] [N_OLD]

OCI.parquet is a part of nvidia/OpenCodeInstruct (CC BY 4.0, commercial use allowed; credit NVIDIA).
Only answers that passed all of their unit tests and scored at least 4 of 5 on every judge point are kept, short
enough for a chat reply. Tasks that resemble a benchmark question are dropped, so the benchmark
still measures skill rather than memory. Needs pyarrow. Nothing from the dataset is executed.
"""
import json, os, random, re, sys
import pyarrow.parquet as pq

part, old, bench, out = sys.argv[1:5]
N_CODE = int(sys.argv[5]) if len(sys.argv) > 5 else 600
N_OLD = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
R = random.Random(11)
old_rows = [json.loads(l) for l in open(old)]
SYS = old_rows[0]["messages"][0]["content"].split(" Use these facts")[0]
NAMES = {m for q in json.load(open(bench)) if q["cat"] == "code" for m in re.findall(r"(\w+)\(", q["q"])}
TOPIC = re.compile(r"palindrom|fizz|prime|fibonacci|anagram|caesar|flatten|nested list|common divisor|gcd|binary search|duplicat|unique elements|"
                   r"subarray|word.{0,20}(frequen|count|occur)|(frequen|count|occur).{0,20}word|query string|e-?mail|sha-?256|chunk|binary (string|repres)|"
                   r"password|ipv?4|ip address|reverse.{0,25}(word|string|list)|power of (two|2)|linked list|occurrences of", re.I)

code, names = [], set()
for b in pq.ParquetFile(part).iter_batches(columns=["input", "output", "llm_judgement", "average_test_score"]):
    for r in b.to_pylist():
        q, a = r["input"].strip(), r["output"].strip()
        if float(r["average_test_score"] or 0) < 1 or not 60 < len(q) < 700 or not 80 < len(a) < 1100:
            continue
        if a.count("```") != 2 or not a.startswith("```python") or not a.endswith("```"):
            continue
        try:
            if any(v["score"] < 4 for v in json.loads(r["llm_judgement"]).values()):
                continue
        except (ValueError, TypeError, KeyError):
            continue
        fn = re.search(r"^def (\w+)", a, re.M)
        if not fn or fn.group(1) in names or fn.group(1) in NAMES or TOPIC.search(q + " " + fn.group(1).replace("_", " ")):
            continue
        names.add(fn.group(1))
        code.append({"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]})
R.shuffle(code); R.shuffle(old_rows)
print(f"{len(code)} usable code tasks")
rows = code[:N_CODE] + old_rows[:N_OLD]
R.shuffle(rows)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"{len(rows)} training examples -> {out}/train.jsonl")
