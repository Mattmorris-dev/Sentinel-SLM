#!/usr/bin/env python3
"""build_sft4.py — round-4 data: round 3 plus list fixes and distilled code answers.

  python3 finetune/build_sft4.py HARVEST_DIR DATA2_DIR OLD_DATA_DIR CODE_JSONL OUT_DIR DISTILL_JSONL

HARVEST_DIR/<n>/q.txt holds a question and HARVEST_DIR/<n>/<ts>.txt the exact prompt
`sentinel --chat` built for it (captured with a stand-in LLM binary), so the facts here match
what the model sees in real use. Also keeps round 2's follow-up/defence/switch examples (with
fact headers corrected), adds coding examples, and replays round 1 so nothing is forgotten.

Round-4 changes: list answers no longer state a count up front (the model committed to "1" and
then stopped after one CVE), multi-CVE lookups get extra copies with the facts in a different
order, and coding answers come from the original Qwen2.5-Coder (DISTILL_JSONL) so its skill stays.
"""
import glob, json, os, random, re, shutil, sys

SYS = ("You are Sentinel, a friendly, concise security assistant. Answer in clear modern English, "
       "in a few short sentences or a short list. To fix a vulnerability, tell the user to upgrade to a "
       "fixed version named in the facts or apply the listed action; never invent commands.")
MARK = "do not invent CVE ids, versions or dates:\n"
harvest, data2, old, code, out = sys.argv[1:6]
rng = random.Random(31)
os.makedirs(out, exist_ok=True)
BAND = {"CRITICAL": "This is the most severe level, so patch it right away.",
        "HIGH": "This is serious, so patch it soon.",
        "MEDIUM": "This is a moderate risk; fix it in your normal update cycle.",
        "LOW": "This is a low risk, but still apply the update when you can."}


def fields(entry):
    f, desc = {}, []
    for line in entry.split("\n")[1:]:
        m = re.match(r"^([A-Z][A-Za-z ]{1,20}): (.*)$", line)
        if m and m.group(1) != "Public exploit":
            f[m.group(1)] = m.group(2).strip()
        else:
            desc.append(line)
    f["desc"] = " ".join(desc).strip()
    return f


def first(t, n=2, cap=400):
    r = " ".join(re.split(r"(?<=[.!?])\s+", t)[:n]).strip()
    return r[:cap].rsplit(" ", 1)[0] + "…" if len(r) > cap else r


def short_action(a):
    a = first(a, 1, 220)
    return "Apply the vendor's updates or mitigations." if "BOD" in a or len(a) < 8 else a


def fix_from(f):
    ver = re.search(r"\b(?:before|fixed in|patched in|upgrade to) (?:version )?v?([0-9][0-9A-Za-z.\-]*[0-9A-Za-z])", f["desc"])
    return f"Upgrade to version {ver.group(1)} or later." if ver else "Apply the vendor's security update for this CVE."


def answer(q, facts):
    ql = q.lower()
    if not facts:
        if "cve-" in ql:
            cid = re.search(r"cve-\d+-\d+", ql).group(0).upper()
            return (f"I don't have {cid} in my database, so I can't give reliable details. "
                    "Refresh Sentinel's CVE data or check the official CVE record.")
        thing = re.sub(r"^(any exploits for|what|are there known exploits in|any vulnerabilities in|is)\s+|"
                       r"\s+(vulnerabilities are being exploited|vulnerable)?\?$", "", q, flags=re.I).strip(" ?")
        return (f"Sentinel's database has no matching CVEs for {thing}. That doesn't prove it's safe: "
                "keep it updated and watch the vendor's security advisories.")
    head, _, body = facts.partition("\n")
    blocks = [b.strip() for b in body.split("\n\n") if b.strip()]
    if head.startswith("[retrieval agent] exact entry"):
        e = blocks[0]
        cid = e.split()[0]
        f = fields(e)
        m = re.match(r"([0-9.]+) (\w+)", f.get("CVSS", ""))
        kevb = next((b for b in blocks[1:] if "KNOWN EXPLOITED" in b.split("\n")[0]), None)
        kf = fields(kevb) if kevb else {}
        who = f.get("Affects", "the affected product").replace("n/a ", "")
        sev = f"{m.group(2).lower()}-severity" if m else ""
        fix = short_action(kf["Action"]) if kf.get("Action") else fix_from(f)
        if m and ("serious" in ql or "severity" in ql or "how bad" in ql):
            return f"{cid} is rated {m.group(2).lower()} severity: CVSS {m.group(1)} out of 10. {BAND.get(m.group(2), '')}"
        if "exploited" in ql or "attackers" in ql:
            if kevb:
                d = re.search(r"added ([0-9-]+)", kevb.split("\n")[0])
                return (f"Yes. {cid} is on CISA's known-exploited list" + (f" (added {d.group(1)})" if d else "")
                        + ", so attackers are using it." + (" It has been used in ransomware." if kf.get("Ransomware use", "").lower() == "known" else "")
                        + f"\n\nWhat to do: {fix}")
            return (f"No. {cid} is not on CISA's known-exploited list, so there's no confirmed active attack in my data."
                    + (f" It is still rated {m.group(2).lower()} (CVSS {m.group(1)}), so apply the fix." if m else ""))
        if "fix" in ql or "patch" in ql:
            return f"To fix {cid} ({first(f.get('Title') or f['desc'], 1, 160).rstrip('.')}): {fix}"
        a = (f"{cid} is a {sev} vulnerability (CVSS {m.group(1)}) in {who}. " if m else f"{cid} affects {who}. ") + first(f["desc"])
        if kevb:
            a += "\n\nIt is on CISA's known-exploited list, so attackers are using it."
        return a + f"\n\nTo fix it: {fix}"
    # keyword search: list every entry in the facts
    term = head.split(":", 1)[-1].strip()
    seen, lines, kev_n = set(), [], 0
    for b in blocks:
        cid = b.split()[0]
        if not cid.startswith("CVE-") or cid in seen:
            continue
        f = fields(b)
        seen.add(cid)
        if not re.search(r"\b(" + "|".join(map(re.escape, term.split("|"))) + r")\b", b, re.I):
            continue                                  # substring hit ("pear" in "appear"): not relevant
        if "KNOWN EXPLOITED" in b.split("\n")[0]:
            if not f.get("Name"):
                continue
            kev_n += 1
            d = re.search(r"added ([0-9-]+)", b.split("\n")[0])
            ln = f"- {cid}: {f['Name']}" + (f" (known exploited, added {d.group(1)})" if d else " (known exploited)")
        else:
            m = re.match(r"([0-9.]+) (\w+)", f.get("CVSS", ""))
            t = f.get("Title") or first(f["desc"], 1, 140)
            if not t:
                continue
            ln = f"- {cid}" + (f" ({m.group(2).lower()}, CVSS {m.group(1)})" if m else "") + f": {t}"
        lines.append(ln)
    if not lines:
        return None
    n = len(lines)
    t = term.replace('|', ' / ')
    intro = (f"Yes. These known-exploited vulnerabilities in Sentinel's database match {t}:"
             if kev_n == n else f"These vulnerabilities in Sentinel's database match {t}:")
    tail = ("\n\nAttackers are actively using " + ("it" if n == 1 else "these") + ". Patch now, and take affected systems "
            "off the internet if you can't." if kev_n else "\n\nUpdate to the latest fixed release to cover them.")
    return intro + "\n" + "\n".join(lines) + tail


def conv(facts, q, a):
    s = SYS + (" Use these facts from Sentinel's database; do not invent CVE ids, versions or dates:\n" + facts if facts else "")
    return {"messages": [{"role": "system", "content": s}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]}


real = []
for d in sorted(glob.glob(os.path.join(harvest, "*"))):
    qf = os.path.join(d, "q.txt")
    ps = [p for p in glob.glob(os.path.join(d, "*.txt")) if not p.endswith("q.txt")]
    if not os.path.exists(qf) or not ps:
        continue
    q = open(qf).read().strip()
    pr = open(ps[0], encoding="utf-8", errors="ignore").read()
    sysmsg = pr.split("<|im_end|>")[0]
    facts = sysmsg.split(MARK, 1)[1].rstrip("\n") if MARK in sysmsg else ""
    a = answer(q, facts)
    if a:
        real.append(conv(facts, q, a))
        head, _, body = facts.partition("\n")
        blocks = [b for b in body.split("\n\n") if b.strip()]
        if not head.startswith("[retrieval agent] exact entry") and a.count("\n- ") >= 2:
            for _ in range(2):                        # same lookup, facts in another order
                rng.shuffle(blocks)
                f2 = head + "\n" + "\n\n".join(blocks)
                a2 = answer(q, f2)
                if a2:
                    real.append(conv(f2, q, a2))

# round-2 examples worth keeping, with the real fact header added
keep = []
for l in open(os.path.join(data2, "train.jsonl")):
    e = json.loads(l)
    s = e["messages"][0]["content"]
    if "matching CVEs for:" in s:
        continue                                      # synthetic list format: replaced by the real one
    if MARK in s:
        pre, facts = s.split(MARK, 1)
        if re.match(r"CVE-\d+-\d+ \(", facts):
            cid = facts.split()[0]
            if "KNOWN EXPLOITED" not in facts:
                facts += "\n\nNot on CISA's known-exploited list."
            e["messages"][0]["content"] = pre + MARK + "[retrieval agent] exact entry:\n" + facts
    if re.search(r"\b1-800-|\(555\)|555-\d{4}", json.dumps(e)):
        continue                                      # no made-up phone numbers
    keep.append(e)
rng.shuffle(keep)
keep = keep[:900]
codex = [json.loads(l) for l in open(code)]
edits = [e for e in codex if e["messages"][2]["content"].startswith("Here is the updated code")]
codex = rng.sample(edits, min(400, len(edits))) + [json.loads(l) for l in open(sys.argv[6])]
oldtr = [json.loads(l) for l in open(os.path.join(old, "train.jsonl"))]
oldtr = [e for e in oldtr if not re.search(r"\b1-800-|555-\d{4}", json.dumps(e))]
replay = rng.sample(oldtr, 600)
pool = real + keep + codex + replay
rng.shuffle(pool)
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for e in pool:
        f.write(json.dumps(e) + "\n")
shutil.copy(os.path.join(old, "eval.jsonl"), os.path.join(out, "eval.jsonl"))
shutil.copy(os.path.join(old, "heldout-ids.txt"), os.path.join(out, "heldout-ids.txt"))
print(f"{len(pool)} examples: {len(real)} from real lookups, {len(keep)} round-2, {len(codex)} coding, {len(replay)} replay")
