#!/usr/bin/env python3
"""build_sft2.py — round-2 fine-tuning data: fixes the weak spots found after round 1.

  python3 finetune/build_sft2.py OLD_DATA_DIR OUT_DIR [N_NEW]

Adds: answers that list every CVE in the facts, correct severity bands, follow-up and
topic-switch conversations (no carry-over), defensive how-tos, and the newest CVEs.
Mixes in a third as many examples from round 1 (OLD_DATA_DIR/train.jsonl) so nothing is
forgotten. Round-1 held-out CVEs stay out of training; eval.jsonl is copied unchanged.
"""
import json, os, random, re, shutil, sys

SYS = ("You are Sentinel, a friendly, concise security assistant. Answer in clear modern English, "
       "in a few short sentences or a short list. To fix a vulnerability, tell the user to upgrade to a "
       "fixed version named in the facts or apply the listed action; never invent commands.")
SYS_FACTS = SYS + " Use these facts from Sentinel's database; do not invent CVE ids, versions or dates:\n"

old, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 1600
rng = random.Random(23)
os.makedirs(out, exist_ok=True)
held = set(open(os.path.join(old, "heldout-ids.txt")).read().split())


def paras(path):
    if not os.path.exists(path):
        return []
    return [p.strip() for p in open(path, encoding="utf-8", errors="ignore").read().split("\n\n") if p.strip()]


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


def conv(facts, turns):
    """turns = [(user, assistant), ...]; facts belong to the last question (as in main.c)."""
    m = [{"role": "system", "content": (SYS_FACTS + facts) if facts else SYS}]
    for u, a in turns:
        m += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return {"messages": m}


BAND = {"CRITICAL": ("9.0–10.0", "This is the most severe level, so patch it right away."),
        "HIGH": ("7.0–8.9", "This is serious, so patch it soon."),
        "MEDIUM": ("4.0–6.9", "This is a moderate risk; fix it in your normal update cycle."),
        "LOW": ("0.1–3.9", "This is a low risk, but still apply the update when you can.")}

# ---------- load data ----------
kev = {p.split()[0]: p for p in paras("corpus/cve_kev/kev.txt")}
cves = {}
for y in ("2024", "2025", "2026"):
    for p in paras(f"corpus/cve_all/cves-{y}.txt"):
        cid = p.split()[0]
        if cid not in held and re.search(r"CVSS: [0-9.]+ (LOW|MEDIUM|HIGH|CRITICAL)", p) and len(p) < 2000:
            cves[cid] = p
ids = list(cves)
rng.shuffle(ids)


def who_of(f):
    w = f.get("Affects", "").replace("n/a ", "").strip()
    return w if w and w.lower() != "n/a" else "the affected product"


def sev_of(f):
    m = re.match(r"([0-9.]+) (\w+)", f.get("CVSS", ""))
    return (m.group(1), m.group(2)) if m else (None, None)


def fix_of(cid, f):
    if cid in kev:
        a = fields(kev[cid]).get("Action", "")
        return first_sentences(a, 1, 300) if a else "Apply the vendor's security update."
    ver = re.search(r"\b(?:before|fixed in|patched in|upgrade to) (?:version )?v?([0-9][0-9A-Za-z.\-]*[0-9A-Za-z])", f["desc"])
    return f"Upgrade to version {ver.group(1)} or later." if ver else "Apply the vendor's security update for this CVE."


def cve_answer(cid, p):
    f = fields(p)
    score, label = sev_of(f)
    a = f"{cid} is a {label.lower()}-severity vulnerability (CVSS {score}) in {who_of(f)}. " + first_sentences(f["desc"])
    if cid in kev:
        a += "\n\nIt is on CISA's known-exploited list, so attackers are using it."
    a += "\n\nTo fix it: " + fix_of(cid, f)
    return a


def facts_for(cid):
    return cves[cid] + ("\n\n" + kev[cid] if cid in kev else "")


# ---------- A. list every match (KEV grouped by product) ----------
by_prod = {}
for cid, p in kev.items():
    prod = fields(p).get("Affects", "")
    if prod:
        by_prod.setdefault(prod, []).append(cid)
multi = [k for k, v in by_prod.items() if 2 <= len(v)]


def multi_example():
    prod = rng.choice(multi)
    picks = rng.sample(by_prod[prod], min(len(by_prod[prod]), rng.choice([2, 2, 3, 4])))
    short = prod.split()[-1] if rng.random() < 0.4 else prod
    facts = f"matching CVEs for: {short.lower()}\n" + "\n\n".join(kev[c][:900] for c in picks)
    lines = []
    for c in picks:
        f = fields(kev[c])
        d = re.search(r"added ([0-9-]+)", kev[c].split("\n")[0])
        ln = f"- {c}: {f.get('Name', 'known exploited vulnerability')}" + (f" (added {d.group(1)})" if d else "")
        if f.get("Ransomware use", "").lower() == "known":
            ln += ", used in ransomware"
        lines.append(ln + ".")
    a = (f"Yes. Sentinel found {len(picks)} known-exploited vulnerabilities in {prod}:\n" + "\n".join(lines)
         + "\n\nAttackers are actively using all of them. Apply the vendor's updates for each one, "
           "and if you can't patch yet, take the affected systems off the internet.")
    q = rng.choice([f"Any exploits for {short}?", f"What {short} vulnerabilities are being exploited?",
                    f"Is {short} being attacked?", f"Are there known exploits in {short}?",
                    f"List the exploited {short} bugs."])
    return conv(facts, [(q, a)])


by_vendor = {}
for cid in ids[:60000]:
    w = who_of(fields(cves[cid]))
    if w != "the affected product":
        by_vendor.setdefault(w, []).append(cid)
vend = [k for k, v in by_vendor.items() if len(v) >= 2]


def vendor_example():
    prod = rng.choice(vend)
    picks = rng.sample(by_vendor[prod], min(len(by_vendor[prod]), rng.choice([2, 3])))
    facts = f"matching CVEs for: {prod.lower()}\n" + "\n\n".join(cves[c][:800] for c in picks)
    lines = []
    for c in picks:
        f = fields(cves[c])
        s, l = sev_of(f)
        lines.append(f"- {c} ({l.lower()}, CVSS {s}): {f.get('Title') or first_sentences(f['desc'], 1, 160)}")
    a = (f"Sentinel has {len(picks)} vulnerabilities on record for {prod}:\n" + "\n".join(lines)
         + "\n\nUpdate to the latest fixed release to cover all of them.")
    q = rng.choice([f"Any vulnerabilities in {prod}?", f"Is {prod} secure?", f"What security issues does {prod} have?"])
    return conv(facts, [(q, a)])


# ---------- B. severity ----------
def severity_example(cid):
    f = fields(cves[cid])
    s, l = sev_of(f)
    rng_, advice = BAND[l]
    a = f"{cid} is rated {l.lower()} severity: CVSS {s} out of 10 (the {l.lower()} band is {rng_}). {advice}"
    q = rng.choice([f"How serious is {cid}?", f"How bad is {cid}?", f"What is the severity of {cid}?",
                    f"Is {cid} critical?", f"What's the CVSS score of {cid}?"])
    return conv(facts_for(cid), [(q, a)])


# ---------- C. conversations ----------
DICT = {}
for line in open("corpus/dictionary/dictionary.txt", encoding="utf-8") if os.path.exists("corpus/dictionary/dictionary.txt") else []:
    DICT.setdefault(line.split(" (", 1)[0], []).append(line.strip())
words = [w for w in DICT if w.isalpha() and w.islower() and len(w) > 3]


def dict_turn():
    w = rng.choice(words)
    s = DICT[w][:2]
    pos = re.search(r"\((\w+)\)", s[0])
    pos = pos.group(1) if pos else "word"
    mean = re.sub(r"^[^:]*: ", "", s[0]).split(" e.g.")[0]
    return "\n".join(s), rng.choice([f"What does {w} mean?", f"Define {w}."]), f"\"{w}\" is {'an' if pos[0] in 'aeiou' else 'a'} {pos} meaning {mean}"


dolly = []
for p in paras("corpus/modern/dolly-chat.txt"):
    m = re.match(r"User: (.*)\nSentinel: (.*)", p, re.S)
    if m and 20 < len(m.group(2)) < 700:
        dolly.append((m.group(1).strip(), m.group(2).strip()))


def any_turn():
    r = rng.random()
    if r < 0.35:
        cid = rng.choice(ids)
        return facts_for(cid), rng.choice([f"Tell me about {cid}.", f"What is {cid}?"]), cve_answer(cid, cves[cid])
    if r < 0.65 and words:
        return dict_turn()
    q, a = rng.choice(dolly)
    return "", q, a


def followup_example():
    cid = rng.choice(ids)
    f = fields(cves[cid])
    s, l = sev_of(f)
    t1 = (rng.choice([f"Tell me about {cid}.", f"What is {cid}?"]), cve_answer(cid, cves[cid]))
    k = rng.random()
    if k < 0.3:
        t2 = (rng.choice(["How do I fix it?", "How do I patch it?", "What should I do about it?"]),
              f"To fix {cid}: {fix_of(cid, f)}")
    elif k < 0.55:
        t2 = (rng.choice(["Explain that more simply.", "Can you say that in plain English?", "ELI5?"]),
              f"In short: {who_of(f)} has a {l.lower()}-severity security flaw. "
              f"{first_sentences(f.get('Title') or f['desc'], 1, 200).rstrip('.')}. The fix: {fix_of(cid, f)}")
    elif k < 0.8:
        if cid in kev:
            a2 = "Yes. It is on CISA's known-exploited list, so attackers are using it now. Patch it first."
        else:
            a2 = (f"It isn't on the known-exploited list in Sentinel's data, so there's no confirmed active attack. "
                  f"It is still rated {l.lower()} (CVSS {s}), so apply the fix.")
        t2 = (rng.choice(["Is it being exploited?", "Are attackers using it?"]), a2)
    else:
        rng_, advice = BAND[l]
        t2 = ("How urgent is it?", f"It is rated {l.lower()} (CVSS {s}). {advice}")
    return conv("", [t1, t2])


def switch_example():
    f1, q1, a1 = any_turn()
    f2, q2, a2 = any_turn()
    return conv(f2, [(q1, a1), (q2, a2)])


# ---------- D. defence how-tos ----------
CWE = {
    "CWE-79": ("cross-site scripting (XSS)", "encode output for the page context, validate input, and use a Content Security Policy"),
    "CWE-89": ("SQL injection", "use parameterised queries or prepared statements, never build SQL from user input, and give the database account least privilege"),
    "CWE-22": ("path traversal", "resolve paths and check they stay inside the allowed folder, and reject '..' and absolute paths"),
    "CWE-78": ("OS command injection", "avoid shell calls with user input; pass arguments as a list and allow-list values"),
    "CWE-94": ("code injection", "never evaluate user input as code and allow-list accepted values"),
    "CWE-918": ("server-side request forgery (SSRF)", "allow-list outbound destinations and block internal and metadata addresses"),
    "CWE-352": ("cross-site request forgery (CSRF)", "use anti-CSRF tokens and SameSite cookies, and re-check sensitive actions"),
    "CWE-502": ("unsafe deserialization", "don't deserialize untrusted data, or use a safe format like JSON with strict type checks"),
    "CWE-862": ("missing authorization", "check permissions on the server for every request and deny by default"),
    "CWE-863": ("incorrect authorization", "check permissions on the server for every request and deny by default"),
    "CWE-639": ("insecure direct object reference (IDOR)", "check that the logged-in user owns each object they request"),
    "CWE-416": ("use-after-free memory corruption", "install the vendor update; memory bugs like this are only fixed by patching"),
    "CWE-787": ("out-of-bounds write", "install the vendor update; memory bugs like this are only fixed by patching"),
    "CWE-125": ("out-of-bounds read", "install the vendor update; memory bugs like this are only fixed by patching"),
    "CWE-122": ("heap buffer overflow", "install the vendor update; memory bugs like this are only fixed by patching"),
    "CWE-200": ("information exposure", "limit what error messages and APIs reveal, and require authentication for sensitive data"),
    "CWE-287": ("improper authentication", "patch, enforce strong authentication with MFA, and limit who can reach the login"),
    "CWE-434": ("unrestricted file upload", "allow-list file types, store uploads outside the web root, and never execute them"),
}


def cwe_example():
    while True:
        cid = rng.choice(ids)
        f = fields(cves[cid])
        w = re.search(r"CWE-\d+", f.get("Weakness", ""))
        if w and w.group(0) in CWE:
            break
    kind, how = CWE[w.group(0)]
    a = (f"{cid} is a {kind} flaw in {who_of(f)}. The direct fix: {fix_of(cid, f)}\n\n"
         f"To defend against {kind} in general, {how}.")
    q = rng.choice([f"How do I protect against {cid}?", f"How do I defend against {cid}?", f"How can I mitigate {cid}?"])
    return conv(facts_for(cid), [(q, a)])


TOPICS = [
    (["phishing"], "- Turn on multi-factor authentication for every account.\n- Check the sender's real address and hover over links before clicking.\n- Never enter passwords from a link in an email; go to the site directly.\n- Report suspicious emails to your IT or security team."),
    (["ransomware"], "- Keep offline or immutable backups and test restoring them.\n- Patch internet-facing systems quickly, starting with known-exploited bugs.\n- Use MFA on remote access and email.\n- Limit admin rights and segment your network so it can't spread."),
    (["SQL injection"], "- Use parameterised queries or prepared statements everywhere.\n- Never build SQL strings from user input.\n- Give the database account only the permissions it needs.\n- Add a web application firewall as an extra layer."),
    (["cross-site scripting", "XSS"], "- Encode output for the context (HTML, attribute, JavaScript).\n- Use a framework that escapes by default.\n- Add a Content Security Policy.\n- Set cookies to HttpOnly so scripts can't read them."),
    (["brute-force login attacks", "password spraying"], "- Require multi-factor authentication.\n- Lock or slow down accounts after repeated failures.\n- Ban common and breached passwords.\n- Alert on many failed logins from one source."),
    (["credential stuffing"], "- Require multi-factor authentication.\n- Check new passwords against breached-password lists.\n- Rate-limit logins and detect bots.\n- Alert users about logins from new devices."),
    (["malware"], "- Keep systems and apps updated.\n- Run endpoint protection (EDR or antivirus).\n- Only install software from trusted sources.\n- Don't give everyday accounts admin rights."),
    (["DDoS attacks"], "- Use a DDoS protection or CDN service in front of your site.\n- Rate-limit expensive requests.\n- Keep spare capacity and an incident plan.\n- Work with your hosting provider on upstream filtering."),
    (["privilege escalation"], "- Patch the operating system and drivers promptly.\n- Give users and services only the access they need.\n- Remove unused admin accounts.\n- Monitor for new admin accounts and unusual process launches."),
    (["remote code execution"], "- Patch internet-facing software first, especially known-exploited bugs.\n- Put services behind a firewall or VPN where possible.\n- Run services with minimal privileges.\n- Monitor for unusual child processes and outbound connections."),
    (["supply chain attacks", "malicious packages"], "- Pin dependency versions and use lockfiles.\n- Scan dependencies for known vulnerabilities.\n- Review new packages before adding them.\n- Verify signatures and use trusted registries."),
    (["man-in-the-middle attacks"], "- Use HTTPS everywhere with HSTS.\n- Avoid untrusted public Wi-Fi or use a VPN.\n- Check certificate warnings instead of clicking through.\n- Use SSH keys and verify host fingerprints."),
    (["social engineering"], "- Verify unusual requests through a second channel, like a phone call.\n- Be wary of urgency and pressure.\n- Train staff with realistic examples.\n- Never share passwords or MFA codes."),
    (["zero-day attacks"], "- Keep layered defences: firewall, EDR, least privilege.\n- Reduce what is exposed to the internet.\n- Monitor for unusual behaviour, not just known signatures.\n- Patch as soon as the vendor releases a fix."),
    (["insider threats"], "- Give people only the access their job needs.\n- Remove access promptly when someone leaves.\n- Log and review access to sensitive data.\n- Require two people for high-risk actions."),
    (["SSRF", "server-side request forgery"], "- Allow-list the hosts your server may call.\n- Block internal IP ranges and cloud metadata addresses.\n- Don't return raw responses to users.\n- Run the service with a restricted network policy."),
    (["path traversal", "directory traversal"], "- Resolve each path and check it stays inside the allowed folder.\n- Reject '..' sequences and absolute paths.\n- Use IDs instead of file names from users.\n- Run the service with least-privilege file access."),
]
DETECT = {
    "phishing": "Look for mismatched sender addresses, urgent requests, unexpected attachments, and links whose real address differs from the text.",
    "ransomware": "Watch for mass file renames or encryption, deleted shadow copies, new remote-access tools, and large unusual outbound transfers.",
    "malware": "Watch for unknown processes, new startup entries, unexpected outbound connections, and EDR alerts.",
    "brute-force login attacks": "Look for many failed logins from one IP, or one password tried across many accounts, in your auth logs.",
    "SQL injection": "Look for quotes, UNION or SLEEP keywords in request logs, and database errors returned to users.",
    "remote code execution": "Look for web or service processes spawning shells, new files in web folders, and unexpected outbound connections.",
}


def topic_example():
    names, body = rng.choice(TOPICS)
    n = rng.choice(names)
    if n in DETECT and rng.random() < 0.35:
        q = rng.choice([f"How do I detect {n}?", f"What are signs of {n}?", f"How can I spot {n}?"])
        return conv("", [(q, DETECT[n])])
    q = rng.choice([f"How do I protect against {n}?", f"How do I prevent {n}?", f"How can I defend against {n}?",
                    f"What's the best defence against {n}?"])
    return conv("", [(q, f"To protect against {n}:\n{body}")])


# ---------- E. newest CVEs ----------
newest = [c for c in ids if c.startswith("CVE-2026")]
kev26 = [c for c, p in kev.items() if "added 2026" in p.split("\n")[0]]


def newest_example():
    if kev26 and rng.random() < 0.35:
        cid = rng.choice(kev26)
        f = fields(kev[cid])
        d = re.search(r"added ([0-9-]+)", kev[cid].split("\n")[0])
        a = (f"Yes. {cid} ({f.get('Name', '')}) was added to CISA's known-exploited list on {d.group(1)}, "
             f"so attackers are using it. {first_sentences(f['desc'], 2)}\n\nWhat to do: {first_sentences(f.get('Action', 'Apply vendor updates.'), 1, 300)}")
        q = rng.choice([f"Is {cid} being exploited?", f"Tell me about {cid}.", f"What is {cid}?"])
        return conv(kev[cid], [(q, a)])
    cid = rng.choice(newest)
    return conv(facts_for(cid), [(rng.choice([f"Tell me about {cid}.", f"What is {cid}?", f"Should I worry about {cid}?"]),
                                  cve_answer(cid, cves[cid]))])


plan = [(multi_example, 0.18), (vendor_example, 0.07), (None, 0.15),     # None = severity
        (followup_example, 0.18), (switch_example, 0.12),
        (cwe_example, 0.10), (topic_example, 0.07), (newest_example, 0.13)]
pool = []
for fn, frac in plan:
    k = int(N * frac)
    if fn is None:
        pool += [severity_example(c) for c in ids[:k]]
    else:
        pool += [fn() for _ in range(k)]
counts = {(fn.__name__ if fn else "severity"): int(N * fr) for fn, fr in plan}
oldtrain = open(os.path.join(old, "train.jsonl")).read().splitlines()
replay = [json.loads(l) for l in rng.sample(oldtrain, min(len(oldtrain), len(pool) // 2))]
pool += replay
rng.shuffle(pool)
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for e in pool:
        f.write(json.dumps(e) + "\n")
shutil.copy(os.path.join(old, "eval.jsonl"), os.path.join(out, "eval.jsonl"))
shutil.copy(os.path.join(old, "heldout-ids.txt"), os.path.join(out, "heldout-ids.txt"))
print(f"{len(pool)} training examples ({len(pool) - len(replay)} new, {len(replay)} replay): {counts}")
