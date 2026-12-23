#!/usr/bin/env python3
"""build_sft14.py — teach the model to adapt a looked-up solution instead of copying it.

  python3 finetune/build_sft14.py OCI.parquet[,..] corpus/code-lib.txt EARLIER_train.jsonl BENCH.json[,..] LAST_train.jsonl[,..] OUT_DIR [N_CODE] [N_OLD]

Each code example's system prompt holds the closest library entry whose code
is clearly *different* from the answer (a near miss), worded as in main.c
(EXAMPLE_INTRO), and the reply is the task's own tested answer. Tasks close to any benchmark question are dropped.
OCI.parquet: nvidia/OpenCodeInstruct (CC BY 4.0; credit NVIDIA). Needs pyarrow. Nothing from the dataset is executed.
"""
import ast, collections, difflib, json, math, os, random, re, sys, types
import pyarrow.parquet as pq

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_codelib.py")).read()
lib = types.ModuleType("codelib"); exec(src.rsplit("\nmain()", 1)[0], lib.__dict__)
parts, libf, old, bench, last, out = sys.argv[1:7]
N_CODE = int(sys.argv[7]) if len(sys.argv) > 7 else 900
N_OLD = int(sys.argv[8]) if len(sys.argv) > 8 else 500
R = random.Random(14)
INTRO = re.search(r'#define EXAMPLE_INTRO "(.*?)" \\\n\s*"(.*?)\\n"', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "main.c")).read())
INTRO = INTRO.group(1) + INTRO.group(2) + "\n"


class Index:
    """The same scoring as code_example() in main.c."""
    def __init__(self, docs):                      # docs: (length, {word: count})
        self.post, self.n = collections.defaultdict(list), len(docs)
        self.av = sum(d[0] for d in docs) / max(1, self.n); self.len = [d[0] for d in docs]
        for i, d in enumerate(docs):
            for w, k in d[1].items():
                self.post[w].append((i, k))

    def top(self, q, want, n):
        c = collections.Counter(lib.words(q))
        for w in lib.words(want):
            c[w] += 2
        sc, top = collections.Counter(), 0
        for w, k in c.items():
            p = self.post.get(w, []); idf = math.log(1 + (self.n - len(p) + .5) / (len(p) + .5)); top += k * idf * 2.2
            for i, t in p:
                sc[i] += k * idf * t * 2.2 / (t + 1.2 * (.25 + .75 * self.len[i] / self.av))
        return [(s / top, i) for i, s in sc.most_common(n)] if top else []


BUILTIN = set("len print range sum max min sorted set list dict tuple str int float bool open input abs round map zip filter any all O log".split())


def called(q):                                     # the function the user names, as in main.c
    return next((w for w in re.findall(r"([A-Za-z_]\w*)\(", q) if w not in BUILTIN), "")


def bare(code):
    """The code without docstrings, comments or its own names' spelling, to judge how much two solutions really share."""
    t = ast.parse(code)
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            n.name = "f"
            if ast.get_docstring(n) and len(n.body) > 1:
                n.body = n.body[1:]
    return re.findall(r"\w+|\S", ast.unparse(t))


L, docs = [], []
for r in open(libf).read().split("\x1e")[1:]:
    head, rest = r.split("\n", 1); prob, code = rest.split("\x1f"); fn, ix = head.split("\t"); ix = ix.split()
    L.append((fn, prob, code.rstrip("\n"))); docs.append((int(ix[0]), {a: int(b) for a, b in (x.split("=") for x in ix[1:])}))
ix = Index(docs)
bq = [q["q"] for b in bench.split(",") for q in json.load(open(b)) if q["cat"] == "code"]
bench_names = {called(q) for q in bq}
near = {L[i][0] for q in bq for s, i in ix.top(q, called(q), 5) if s >= 0.3}      # library problems a bench question resembles
old_rows = [json.loads(l) for l in open(old)]
SYS = old_rows[0]["messages"][0]["content"].split(" Use these facts")[0]
used = {json.loads(l)["messages"][1]["content"] for f in last.split(",") for l in open(f)}

rows, names = [], collections.Counter()
pool = [r for p in parts.split(",") for r in pq.read_table(p, columns=["input", "output", "llm_judgement", "average_test_score"]).to_pylist()
        if float(r["average_test_score"] or 0) == 1 and 60 < len(r["input"]) < 600 and len(r["output"]) < 1000]
R.shuffle(pool)
for r in pool:
    if len(rows) == N_CODE:
        break
    q, m = r["input"].strip(), re.fullmatch(r"```python\n(.*?)\n?```", r["output"].strip(), re.S)
    if not m or q in used or "```" in m.group(1):
        continue
    try:
        if any(v["score"] < 5 for v in json.loads(r["llm_judgement"]).values()):
            continue
    except (ValueError, TypeError, KeyError):
        continue
    fn, code = lib.tidy(m.group(1))
    if not fn or names[fn] >= 2 or fn in bench_names or fn in near or not re.search(r"\b%s\b" % re.escape(fn), q):
        continue
    want = called(q)
    for s, i in ix.top(q, want, 40):
        n, prob, ex = L[i]
        if s < 0.3:
            break
        if n == fn or ex == code or prob[:80] == " ".join(q.split())[:80] or len(prob) + len(ex) + len(q) + len(code) > 1750:
            continue                                # short enough not to be cut in training
        if difflib.SequenceMatcher(None, bare(ex), bare(code), autojunk=False).ratio() > 0.6:
            continue                                # nearly the same solution: it would teach copying
        if want and want != n and not re.search(r"\b%s\b" % re.escape(want), ex):
            ex = re.sub(r"\b%s\b" % re.escape(n), want, ex)      # main.c renames it too
        rows.append({"messages": [{"role": "system", "content": f"{SYS}{INTRO}Problem: {prob}\n```python\n{ex}\n```\n"},
                                  {"role": "user", "content": q}, {"role": "assistant", "content": f"```python\n{code}\n```"}]})
        names[fn] += 1
        break
R.shuffle(old_rows)
print(f"{len(rows)} adapt-an-example tasks, {min(N_OLD, len(old_rows))} older ones")
rows += old_rows[:N_OLD]
R.shuffle(rows)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
