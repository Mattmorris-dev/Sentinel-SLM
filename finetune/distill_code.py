#!/usr/bin/env python3
"""distill_code.py — coding answers written by a teacher model, to keep coding skill during fine-tunes.

  python3 finetune/distill_code.py GLAIVE_PART LLAMA_BIN TEACHER.gguf OUT.jsonl [N]

Takes coding questions from glaive-code-assistant-v3 (Apache-2.0) and has the teacher (e.g. the
original Qwen2.5-Coder-Instruct, Apache-2.0) answer them under Sentinel's system prompt. Training on
the base model's own answers stops a fine-tune from eroding the coding skill it started with.
Keeps only complete answers (closed code fence, not cut off). Appends, so it can be resumed.
"""
import json, os, random, re, subprocess, sys, tempfile

SYS = ("You are Sentinel, a friendly, concise security assistant. Answer in clear modern English, "
       "in a few short sentences or a short list. To fix a vulnerability, tell the user to upgrade to a "
       "fixed version named in the facts or apply the listed action; never invent commands.")
part, llama, teacher, out = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 600
# weights: languages people ask a security assistant about most
WANT = {"c": 3, "bash": 3, "python": 3, "cpp": 2, "javascript": 2, "sql": 2, "go": 2, "rust": 2, "powershell": 2,
        "java": 1, "csharp": 1, "php": 1, "typescript": 1, "ruby": 1, "assembly": 1, "html": 1, "kotlin": 1,
        "swift": 1, "perl": 1, "lua": 1}
ALIAS = {"js": "javascript", "ts": "typescript", "py": "python", "python3": "python", "c++": "cpp", "cs": "csharp",
         "c#": "csharp", "sh": "bash", "shell": "bash", "golang": "go", "rs": "rust", "asm": "assembly",
         "nasm": "assembly", "mysql": "sql", "postgresql": "sql", "ps1": "powershell"}
rng = random.Random(11)

txt = open(part, encoding="utf-8", errors="ignore").read()
dec, i, by = json.JSONDecoder(), txt.index("{"), {}
while True:
    try:
        o, j = dec.raw_decode(txt, i)
    except ValueError:
        break
    q, a = o.get("question", ""), o.get("answer", "")
    m = re.search(r"```(\w[\w+#-]*)", a)
    if m and 30 < len(q) < 320:
        lang = ALIAS.get(m.group(1).lower(), m.group(1).lower())
        if lang in WANT:
            by.setdefault(lang, []).append(q.strip())
    k = txt.find("{", j)
    if k < 0:
        break
    i = k
tot = sum(WANT.values())
qs = []
for lang, w in WANT.items():
    pool = by.get(lang, [])
    rng.shuffle(pool)
    qs += [(lang, q) for q in pool[: N * w // tot]]
rng.shuffle(qs)

done = set()
if os.path.exists(out):
    done = {json.loads(l)["messages"][1]["content"] for l in open(out)}
kept = len(done)
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
    pf = tf.name
for n, (lang, q) in enumerate(qs):
    if q in done:
        continue
    with open(pf, "w") as f:
        f.write(f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n")
    try:
        a = subprocess.run([llama, "-m", teacher, "-no-cnv", "--no-display-prompt", "-n", "380", "--temp", "0.2",
                            "--repeat-penalty", "1.05", "-c", "2048", "-t", "4", "-f", pf],
                           capture_output=True, text=True, timeout=300).stdout
    except subprocess.TimeoutExpired:
        continue
    a = a.split("<|im_end|>")[0].replace("[end of text]", "").strip()
    if a.count("```") < 2 or a.count("```") % 2 or len(a) > 1800 or len(a) < 60:
        continue                                          # cut off or no code: skip
    with open(out, "a") as fo:
        fo.write(json.dumps({"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": q},
                                          {"role": "assistant", "content": a}]}) + "\n")
    kept += 1
    if (n + 1) % 25 == 0:
        print(f"{kept} kept / {n + 1} tried", flush=True)
os.unlink(pf)
print(f"done: {kept} answers -> {out}")
