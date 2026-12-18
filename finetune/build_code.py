#!/usr/bin/env python3
"""build_code.py — coding examples in many languages for Sentinel's fine-tune.

  python3 finetune/build_code.py RAW_DIR OUT.jsonl [N_QA] [N_EDIT]

RAW_DIR holds (commercial-use licences only):
  glaive.part        start of glaiveai/glaive-code-assistant-v3 (Apache-2.0): coding Q&A
  cpft-<lang>.jsonl  start of bigcode/commitpackft per language (MIT): real code edits
Keeps examples short enough for training (MAXLEN 640 tokens) and balances languages.
"""
import glob, json, os, random, re, sys

SYS = ("You are Sentinel, a friendly, concise security assistant. Answer in clear modern English, "
       "in a few short sentences or a short list. To fix a vulnerability, tell the user to upgrade to a "
       "fixed version named in the facts or apply the listed action; never invent commands.")
raw, out = sys.argv[1], sys.argv[2]
N_QA = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
N_EDIT = int(sys.argv[4]) if len(sys.argv) > 4 else 800
rng = random.Random(7)


def ex(q, a):
    return {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": q},
                         {"role": "assistant", "content": a}]}


# ---- Glaive Q&A: stream objects out of the (partial) JSON array ----
LANGS = {"python", "javascript", "typescript", "java", "cpp", "c", "csharp", "go", "rust", "php", "ruby", "bash",
         "sql", "kotlin", "swift", "html", "css", "scala", "r", "dart", "lua", "perl", "haskell", "powershell",
         "assembly", "objective-c", "elixir", "julia", "matlab", "fortran", "vb", "fsharp", "clojure", "zig"}
ALIAS = {"js": "javascript", "jsx": "javascript", "ts": "typescript", "tsx": "typescript", "py": "python",
         "python3": "python", "c++": "cpp", "cs": "csharp", "c#": "csharp", "sh": "bash", "shell": "bash",
         "golang": "go", "rs": "rust", "kt": "kotlin", "asm": "assembly", "nasm": "assembly", "x86asm": "assembly",
         "objc": "objective-c", "objectivec": "objective-c", "mysql": "sql", "postgresql": "sql", "ps1": "powershell",
         "vbnet": "vb", "vba": "vb", "f#": "fsharp"}
txt = open(os.path.join(raw, "glaive.part"), encoding="utf-8", errors="ignore").read()
dec, i, by_lang = json.JSONDecoder(), txt.index("{"), {}
while True:
    try:
        o, j = dec.raw_decode(txt, i)
    except ValueError:
        break
    q, a = o.get("question", ""), o.get("answer", "")
    if 40 < len(q) < 900 and 80 < len(a) < 1500 and "```" in a:
        m = re.search(r"```(\w[\w+#-]*)", a)
        lang = (m.group(1).lower() if m else "other")
        lang = ALIAS.get(lang, lang)
        if lang in LANGS:
            by_lang.setdefault(lang, []).append(ex(q.strip(), a.strip()))
    k = txt.find("{", j)
    if k < 0:
        break
    i = k
qa = []
langs = sorted(by_lang, key=lambda l: -len(by_lang[l]))
per = max(10, N_QA // max(1, len([l for l in langs if len(by_lang[l]) >= 10])))
for l in langs:
    rng.shuffle(by_lang[l])
    qa += by_lang[l][:per]
rng.shuffle(qa)
qa = qa[:N_QA]

# ---- CommitPackFT edits: "here is my code, <commit message>" -> new code ----
edits = []
files = sorted(glob.glob(os.path.join(raw, "cpft-*.jsonl")))
per_e = max(5, N_EDIT // max(1, len(files)))
for f in files:
    lang = os.path.basename(f)[5:-6]
    got = []
    for line in open(f, encoding="utf-8", errors="ignore"):
        try:
            o = json.loads(line)
        except ValueError:
            continue                                  # last line of a partial download
        old, new, msg = o.get("old_contents", ""), o.get("new_contents", ""), o.get("subject") or o.get("message", "")
        msg = msg.strip().split("\n")[0]
        if (40 < len(old) < 900 and 40 < len(new) < 1000 and old != new and 12 < len(msg) < 120
                and not msg.lower().startswith(("merge", "update readme", "bump", "wip"))):
            fence = {"c++": "cpp", "c#": "csharp"}.get(lang, lang)
            q = f"Here is my {lang} code:\n```{fence}\n{old.strip()}\n```\n{msg[0].upper() + msg[1:]}."
            got.append(ex(q, f"Here is the updated code:\n```{fence}\n{new.strip()}\n```"))
    rng.shuffle(got)
    edits += got[:per_e]
rng.shuffle(edits)
edits = edits[:N_EDIT]

with open(out, "w") as fo:
    for e in qa + edits:
        fo.write(json.dumps(e) + "\n")
print(f"{len(qa)} Q&A ({len(langs)} languages, top: {', '.join(langs[:12])}) + {len(edits)} code edits "
      f"({len(files)} languages) -> {out}")
