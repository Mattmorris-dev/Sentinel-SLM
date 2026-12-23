#!/usr/bin/env python3
"""build_codelib.py — library of solved Python problems that --chat looks up before writing code.

  python3 finetune/build_codelib.py OCI.parquet[,..] corpus/code-lib.txt [MAX_PER_NAME]

OCI.parquet is a part of nvidia/OpenCodeInstruct (CC BY 4.0, commercial use allowed; credit NVIDIA). Keeps only
answers that passed all their unit tests with full marks from the judge. Example calls are cut, so only imports,
functions and classes remain. Nothing from the dataset is executed (ast.parse only reads it). Needs pyarrow.

Each record: \\x1e NAME \\t INDEX \\n PROBLEM \\x1f CODE, where INDEX is "length word=count word=count ...".
words() must match code_words() in main.c.
"""
import ast, collections, json, re, sys
import pyarrow.parquet as pq

STOP = set("a an the of to in and or that is are write python function returns return given takes from for with by it as if on be "
           "this which your task you should using use such like c def str int list bool each its into will has have not input output "
           "example true false".split())


def words(t):
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t).lower()
    out = []
    for w in re.findall(r"[a-z]+|[0-9]+", t):
        if w not in STOP:
            out.append(re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w)
    return out


def tidy(src):
    """Imports, constants, functions and classes only: a leftover example call gets copied into replies under the wrong name."""
    try:
        body = ast.parse(src).body
    except (SyntaxError, ValueError):
        return None, None
    defs = [i for i, n in enumerate(body) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    if not defs:
        return None, None
    lines, keep = src.split("\n"), []
    for i, n in enumerate(body):
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)) or (isinstance(n, ast.Assign) and i < defs[-1]):
            first = min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])])
            keep.append("\n".join(lines[first - 1:n.end_lineno]))
    fn = next((n.name for n in body if isinstance(n, ast.FunctionDef)), None)
    return fn, "\n".join(keep)


def main():
    parts, out = sys.argv[1].split(","), sys.argv[2]
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    seen, per, n = set(), collections.Counter(), 0
    with open(out, "w") as f:
        for p in parts:
            for b in pq.ParquetFile(p).iter_batches(columns=["input", "output", "llm_judgement", "average_test_score"]):
                for r in b.to_pylist():
                    q, a = r["input"].strip(), r["output"].strip()
                    if float(r["average_test_score"] or 0) < 1 or len(q) > 1200 or len(a) > 1600:
                        continue
                    m = re.fullmatch(r"```python\n(.*?)\n?```", a, re.S)
                    if not m or "```" in m.group(1):
                        continue
                    try:
                        if any(v["score"] < 5 for v in json.loads(r["llm_judgement"]).values()):
                            continue
                    except (ValueError, TypeError, KeyError):
                        continue
                    fn, code = tidy(m.group(1))
                    if not fn or len(code) > 1300 or code in seen or per[fn] >= cap or re.search(r"[\x00-\x08\x0b-\x1f]", q + code):
                        continue
                    seen.add(code); per[fn] += 1; n += 1
                    c = collections.Counter(words(q[:400]))
                    for w in words(fn):
                        c[w] += 3
                    idx = " ".join([str(sum(c.values()))] + [f"{w}={k}" for w, k in c.items()])
                    f.write(f"\x1e{fn}\t{idx}\n{' '.join(q[:500].split())}\x1f{code}\n")
    print(f"{n} solved problems -> {out}")


main()
