#!/usr/bin/env python3
"""build_sft12.py — data for rounds 12 and up: tested Python answers plus a refresher of earlier skills.

  python3 finetune/build_sft12.py OCI.parquet EARLIER_train.jsonl BENCH.json,HARD.json LAST_train.jsonl OUT_DIR [N_CODE] [N_OLD] [MIN_SCORE]

OCI.parquet and LAST_train.jsonl can each be a comma-separated list. OCI.parquet is a part of nvidia/OpenCodeInstruct (CC BY 4.0, commercial use allowed; credit NVIDIA).
Only answers that passed all of their unit tests and scored at least MIN_SCORE (default 4) of 5 on every judge point are kept, short
enough for a chat reply. Tasks already used last round (LAST_train.jsonl) or that resemble a benchmark question are dropped, so the benchmark
still measures skill rather than memory. Needs pyarrow. Nothing from the dataset is executed.
"""
import json, os, random, re, sys
import pyarrow.parquet as pq

part, old, bench, last, out = sys.argv[1:6]
N_CODE = int(sys.argv[6]) if len(sys.argv) > 6 else 900
N_OLD = int(sys.argv[7]) if len(sys.argv) > 7 else 700
MIN = int(sys.argv[8]) if len(sys.argv) > 8 else 4
R = random.Random(12)
old_rows = [json.loads(l) for l in open(old)]
SYS = old_rows[0]["messages"][0]["content"].split(" Use these facts")[0]
NAMES = {m for b in bench.split(",") for q in json.load(open(b)) if q["cat"] == "code" for m in re.findall(r"(\w+)\(", q["q"])}
TOPIC = re.compile(r"palindrom|fizz|prime|fibonacci|anagram|caesar|flatten|nested list|common divisor|gcd|binary search|duplicat|unique elements|"
                   r"subarray|word.{0,20}(frequen|count|occur)|(frequen|count|occur).{0,20}word|query string|e-?mail|sha-?256|chunk|binary (string|repres)|"
                   r"password|ipv?4|ip address|reverse.{0,25}(word|string|list)|power of (two|2)|linked list|occurrences of|"
                   r"interval|bracket|parenthes|balanced|roman|run.?length|transpose|most (common|frequent)|top.?k|levenshtein|edit.?distance|"
                   r"(human|file).{0,12}size|shortest.?path|topolog|rotat|dotted|nested dict|snake|camel|two.?sum|(add|sum)s? (up )?to (a |the )?(given )?target|"
                   r"duration|subnet|cidr|path traversal|safe.?join|credit card|card number|luhn|group.?by|spiral|coin|common subsequence|\blcs\b|"
                   r"moving average|sliding window|version|\bxor|permutation|compare.{0,20}dict|dict.{0,20}differ|csv|log (line|file)", re.I)
USED = {json.loads(l)["messages"][1]["content"] for f in last.split(",") for l in open(f)}

code, names = [], set()
for b in (b for p in part.split(",") for b in pq.ParquetFile(p).iter_batches(columns=["input", "output", "llm_judgement", "average_test_score"])):
    for r in b.to_pylist():
        q, a = r["input"].strip(), r["output"].strip()
        if float(r["average_test_score"] or 0) < 1 or not 60 < len(q) < 700 or not 80 < len(a) < 1100:
            continue
        if a.count("```") != 2 or not a.startswith("```python") or not a.endswith("```"):
            continue
        try:
            if any(v["score"] < MIN for v in json.loads(r["llm_judgement"]).values()):
                continue
        except (ValueError, TypeError, KeyError):
            continue
        fn = re.search(r"^def (\w+)", a, re.M)
        if not fn or fn.group(1) in names or fn.group(1) in NAMES or q in USED or TOPIC.search(q + " " + fn.group(1).replace("_", " ")):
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
