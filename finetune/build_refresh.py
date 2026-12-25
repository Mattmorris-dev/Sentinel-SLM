#!/usr/bin/env python3
"""build_refresh.py — a short refresher round: grounded answers from an earlier round plus some recent code tasks.

  python3 finetune/build_refresh.py EARLIER_train.jsonl CODE_train.jsonl OUT_DIR [N_FACTS] [N_CODE] [SEED]

Used after a long code round, when the model still knows its facts but has drifted from the answer style
(for example dropping the leading "Yes."/"No." on "Is CVE-X being exploited?"). Every yes/no exploited
question in EARLIER is kept; the rest of N_FACTS is other grounded or general examples; N_CODE code tasks
come from CODE so the new coding skill is kept.
"""
import json, os, random, sys

old, code, out = sys.argv[1:4]
N_FACTS = int(sys.argv[4]) if len(sys.argv) > 4 else 500
N_CODE = int(sys.argv[5]) if len(sys.argv) > 5 else 300
R = random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 18)


def is_code(r):
    u = r["messages"][1]["content"]
    return u.startswith("You are") or "Your task" in u


old_rows = [json.loads(l) for l in open(old)]
yesno = [r for r in old_rows if r["messages"][-1]["content"].startswith(("Yes. CVE-", "No. CVE-"))]
rest = [r for r in old_rows if r not in yesno and not is_code(r)]
R.shuffle(rest)
facts = yesno + rest[:max(0, N_FACTS - len(yesno))]
codes = [r for r in (json.loads(l) for l in open(code)) if is_code(r)]
R.shuffle(codes)
rows = facts + codes[:N_CODE]
R.shuffle(rows)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(yesno)} yes/no, {len(facts) - len(yesno)} other facts, {len(rows) - len(facts)} code -> {out}/train.jsonl")
