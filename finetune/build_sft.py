#!/usr/bin/env python3
"""build_sft.py — turn Sentinel's corpus into chat fine-tuning data for SmolLM2.

Every security answer is built only from the facts shown in the system prompt, so the
model learns to answer from Sentinel's lookups instead of inventing details. Everyday
English Q&A (Dolly) is mixed in so it keeps its general language skills.

  python3 finetune/build_sft.py OUT_DIR [N_TOTAL]
writes OUT_DIR/train.jsonl, OUT_DIR/eval.jsonl, OUT_DIR/heldout-ids.txt
"""
import glob, json, os, random, re, sys

SYS = ("You are Sentinel, a friendly, concise security assistant. Answer in clear modern English, "
       "in a few short sentences or a short list. To fix a vulnerability, tell the user to upgrade to a "
       "fixed version named in the facts or apply the listed action; never invent commands.")
SYS_FACTS = SYS + " Use these facts from Sentinel's database; do not invent CVE ids, versions or dates:\n"

out = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
rng = random.Random(11)
os.makedirs(out, exist_ok=True)


def paras(path, limit=None):
    if not os.path.exists(path):
        return []
    ps = [p.strip() for p in open(path, encoding="utf-8", errors="ignore").read().split("\n\n") if p.strip()]
    return ps[:limit] if limit else ps


def fields(entry):
    f, desc = {}, []
    for line in entry.split("\n")[1:]:
        m = re.match(r"^([A-Z][A-Za-z ]{1,20}): (.*)$", line)
        if m and m.group(1) != "Public exploit":
            f[m.group(1)] = m.group(2).strip()
        elif line.startswith("Public exploit: "):
            f.setdefault("exploits", []).append(line[16:])
        else:
            desc.append(line)
    f["desc"] = " ".join(desc).strip()
    return f


def first_sentences(t, n=2, cap=420):
    s = re.split(r"(?<=[.!?])\s+", t)
    r = " ".join(s[:n]).strip()
    return r[:cap].rsplit(" ", 1)[0] + "…" if len(r) > cap else r


def msg(facts, q, a):
    m = [{"role": "system", "content": (SYS_FACTS + facts) if facts else SYS},
         {"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return {"messages": m}


# ---------- CVEs (2024-2026, HIGH/CRITICAL) ----------
kev = {}
for p in paras("corpus/cve_kev/kev.txt"):
    cid = p.split()[0]
    kev[cid] = p
cves = []
for y in ("2024", "2025", "2026"):
    for p in paras(f"corpus/cve_all/cves-{y}.txt"):
        if re.search(r"CVSS: [0-9.]+ (HIGH|CRITICAL)", p) and len(p) < 2500:
            cves.append(p)
rng.shuffle(cves)
held = cves[:150]
cves = cves[150:]
open(os.path.join(out, "heldout-ids.txt"), "w").write("\n".join(p.split()[0] for p in held) + "\n")


def cve_example(p):
    cid = p.split()[0]
    f = fields(p)
    sev = f.get("CVSS", "")
    m = re.match(r"([0-9.]+) (\w+)", sev)
    who = f.get("Affects", "the affected product").replace("n/a ", "").strip()
    if who.lower() in ("n/a", ""):
        who = "the affected product"
    a = f"{cid} is a {m.group(2).lower()} vulnerability (CVSS {m.group(1)}) in {who}. " if m else f"{cid} affects {who}. "
    a += first_sentences(f["desc"])
    ver = re.search(r"\bbefore (?:version )?v?([0-9][0-9A-Za-z.\-]*[0-9A-Za-z])", f["desc"])
    facts = p
    if cid in kev:
        kf = fields(kev[cid])
        facts += "\n\n" + kev[cid]
        a += f"\n\nIt is on CISA's known-exploited list (attackers are using it)."
        if kf.get("Action"):
            a += f" Recommended action: {kf['Action']}"
    elif ver:
        a += f"\n\nTo fix it, upgrade to version {ver.group(1)} or later."
    else:
        a += "\n\nTo fix it, apply the vendor's security update for this CVE."
    if f.get("exploits"):
        a += f"\n\nA public exploit exists: {f['exploits'][0]}."
    q = rng.choice([f"What is {cid}?", f"Tell me about {cid}.", f"What is {cid} and how do I fix it?",
                    f"Should I worry about {cid}?", f"Explain {cid} in simple terms."])
    return msg(facts, q, a)


# ---------- known exploited ----------
def kev_example(p):
    cid = p.split()[0]
    f = fields(p)
    date = re.search(r"added ([0-9-]+)", p.split("\n")[0])
    a = (f"Yes. {cid} ({f.get('Name', '')}) is on CISA's Known Exploited Vulnerabilities list"
         + (f", added {date.group(1)}" if date else "") + ", so attackers are actively using it. "
         + first_sentences(f["desc"], 2))
    if f.get("Ransomware use", "").lower() == "known":
        a += " It has been used in ransomware campaigns."
    if f.get("Action"):
        a += f"\n\nWhat to do: {f['Action']}"
    q = rng.choice([f"Is {cid} being exploited?", f"Are attackers using {cid}?",
                    f"Is {cid} on the known exploited list?"])
    return msg(p, q, a)


# ---------- Metasploit ----------
def msf_example(p):
    lines = p.split("\n")
    m = re.match(r"Metasploit (\w+): (.*) \((.*)\)$", lines[0])
    if not m:
        return None
    kind, name, full = m.groups()
    meta = lines[1] if len(lines) > 1 else ""
    desc = " ".join(lines[2:])
    cv = re.findall(r"CVE-\d{4}-\d+", meta)
    if cv and rng.random() < 0.5:
        q = rng.choice([f"Are there exploits for {cv[0]}?", f"Is there a Metasploit module for {cv[0]}?"])
        a = f"Yes. Metasploit has a {kind} module for {cv[0]}: \"{name}\" ({full}). {first_sentences(desc, 2)}"
        a += "\n\nPatch or isolate affected systems, because a ready-made exploit makes attacks easy."
    else:
        q = rng.choice([f"How does the \"{name}\" exploit work?", f"What does the Metasploit module {full} do?"])
        a = f"{first_sentences(desc, 3)}" + (f" It is linked to {', '.join(cv[:2])}." if cv else "")
    return msg(p, q, a)


# ---------- GitHub advisories ----------
def ghsa_example(p):
    lines = p.split("\n")
    head = lines[0]
    summ = next((l[9:] for l in lines if l.startswith("Summary: ")), "")
    aff = next((l[9:] for l in lines if l.startswith("Affects: ")), "")
    if not summ or not aff:
        return None
    pkg = re.sub(r"\s*\(.*", "", aff.split(";")[0]).strip()
    fixed = re.search(r"fixed in ([^)]+)\)", aff)
    cv = re.findall(r"CVE-\d{4}-\d+", head)
    a = f"Yes. {pkg} has a known vulnerability: {summ}" + (f" ({cv[0]})" if cv else "") + "."
    a += f"\n\nFix: upgrade to {fixed.group(1)} or later." if fixed else "\n\nNo fixed version is listed yet; limit exposure or switch packages."
    q = rng.choice([f"Is {pkg} vulnerable?", f"Any security issues with {pkg}?", f"Should I update {pkg}?"])
    return msg(p[:1500], q, a)


# ---------- dictionary ----------
def dict_examples(n):
    exs = []
    d = {}
    if os.path.exists("corpus/dictionary/dictionary.txt"):
        for line in open("corpus/dictionary/dictionary.txt", encoding="utf-8"):
            w = line.split(" (", 1)[0]
            d.setdefault(w, []).append(line.strip())
    words = [w for w in d if w.isalpha() and w.islower() and len(w) > 3 and len(d[w]) >= 2]
    rng.shuffle(words)
    for w in words[:n]:
        senses = d[w][:3]
        first = re.sub(r"^[^:]*: ", "", senses[0]).split(" e.g.")[0]
        pos = re.search(r"\((\w+)\)", senses[0]).group(1)
        a = f"\"{w}\" is {'an' if pos[0] in 'aeiou' else 'a'} {pos} meaning {first}"
        if len(senses) > 1:
            a += f" It can also mean {re.sub(r'^[^:]*: ', '', senses[1]).split(' e.g.')[0]}"
        exs.append(msg("\n".join(senses), rng.choice([f"What does {w} mean?", f"Define {w}.", f"What is the meaning of {w}?"]), a))
    return exs


# ---------- everyday English (Dolly) ----------
def dolly_examples(n):
    exs = []
    for p in paras("corpus/modern/dolly-chat.txt"):
        m = re.match(r"User: (.*)\nSentinel: (.*)", p, re.S)
        if m and 20 < len(m.group(2)) < 1500:
            exs.append(msg("", m.group(1).strip(), m.group(2).strip()))
    rng.shuffle(exs)
    return exs[:n]


def unknown_examples(n):
    exs = []
    for _ in range(n):
        cid = f"CVE-20{rng.randint(15, 26)}-{rng.randint(10000, 99999)}"
        exs.append(msg("", rng.choice([f"What is {cid}?", f"Tell me about {cid}."]),
                       f"I don't have {cid} in my database, so I can't give you reliable details. "
                       "Refresh Sentinel's CVE data (./train-cve.sh NOTRAIN=1) or check the official CVE record."))
    return exs


sec_n = int(N * 0.55)
pool = []
pool += [cve_example(p) for p in cves[: int(sec_n * 0.40)]]
pool += [kev_example(p) for p in rng.sample(list(kev.values()), min(len(kev), int(sec_n * 0.15)))]
msf = paras("corpus/exploits/metasploit.txt")
pool += [e for e in (msf_example(p) for p in rng.sample(msf, min(len(msf), int(sec_n * 0.20)))) if e]
gh = [p for p in paras("corpus/exploits/ghsa.txt") if " CRITICAL " in p.split("\n")[0] or " HIGH " in p.split("\n")[0]]
pool += [e for e in (ghsa_example(p) for p in rng.sample(gh, min(len(gh), int(sec_n * 0.15)))) if e]
pool += dict_examples(int(N * 0.08))
pool += unknown_examples(int(N * 0.02))
pool += dolly_examples(N - len(pool))
rng.shuffle(pool)
ev = [cve_example(p) for p in held[:60]] + dolly_examples(40)[:40]
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for e in pool:
        f.write(json.dumps(e) + "\n")
with open(os.path.join(out, "eval.jsonl"), "w") as f:
    for e in ev:
        f.write(json.dumps(e) + "\n")
print(f"{len(pool)} training examples, {len(ev)} eval examples -> {out}")
