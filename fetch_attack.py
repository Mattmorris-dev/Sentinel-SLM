#!/usr/bin/env python3
"""fetch_attack.py — MITRE ATT&CK (Enterprise) as plain-text entries for Sentinel's lookups.

  python3 fetch_attack.py [enterprise-attack.json]      -> corpus/attack/attack.txt

Downloads the STIX bundle from github.com/mitre/cti if no file is given. One entry per
technique, blank-line separated:

  T1059.001 PowerShell
  Tactic: execution
  <two sentences of description>
  Mitigation: M1042 Disable or Remove Feature or Program: <how it applies>
  Detection: <one sentence>

ATT&CK licence (commercial use allowed): "© The MITRE Corporation. This work is reproduced
and distributed with the permission of The MITRE Corporation." The licence text is copied to
corpus/attack/LICENSE.txt.
"""
import json, os, re, sys, urllib.request

URL = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"
LIC = "https://raw.githubusercontent.com/mitre/cti/master/LICENSE.txt"


def clean(t):
    t = re.sub(r"\(Citation:[^)]*\)", "", t or "")
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)          # markdown links -> text
    t = re.sub(r"<code>|</code>", "", t)
    return re.sub(r"\s+", " ", t).strip()


def sentences(t, n):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", clean(t))
    return " ".join(parts[:n]).strip()


def main():
    os.makedirs("corpus/attack", exist_ok=True)
    if len(sys.argv) > 1:
        data = json.load(open(sys.argv[1]))
    else:
        data = json.load(urllib.request.urlopen(URL))
    try:
        open("corpus/attack/LICENSE.txt", "wb").write(urllib.request.urlopen(LIC).read())
    except Exception:
        pass
    objs = {o["id"]: o for o in data["objects"]}
    live = lambda o: not o.get("revoked") and not o.get("x_mitre_deprecated")
    mit = {}
    for r in data["objects"]:
        if r.get("type") == "relationship" and r.get("relationship_type") == "mitigates" and live(r):
            src, dst = objs.get(r["source_ref"]), objs.get(r["target_ref"])
            if src and dst and live(src):
                ext = next((e["external_id"] for e in src.get("external_references", []) if e.get("source_name") == "mitre-attack"), "")
                mit.setdefault(dst["id"], []).append(f"{ext} {src['name']}: {sentences(r.get('description', ''), 1)}")
    out = []
    for o in data["objects"]:
        if o.get("type") != "attack-pattern" or not live(o):
            continue
        tid = next((e["external_id"] for e in o.get("external_references", []) if e.get("source_name") == "mitre-attack"), None)
        if not tid:
            continue
        name = o["name"]
        if "." in tid:                                       # sub-technique: "Command and Scripting Interpreter: PowerShell"
            parent = next((p for p in data["objects"] if p.get("type") == "attack-pattern" and
                           any(e.get("external_id") == tid.split(".")[0] for e in p.get("external_references", []))), None)
            if parent:
                name = f"{parent['name']}: {name}"
        tactics = ", ".join(p["phase_name"] for p in o.get("kill_chain_phases", []))
        lines = [f"{tid} {name}", f"Tactic: {tactics}", sentences(o.get("description", ""), 2)]
        for m in mit.get(o["id"], [])[:4]:
            lines.append("Mitigation: " + m)
        det = sentences(o.get("x_mitre_detection", ""), 1)
        if det:
            lines.append("Detection: " + det)
        out.append("\n".join(l for l in lines if l.strip()))
    out.sort(key=lambda e: [int(x) for x in re.findall(r"\d+", e.split()[0])])
    with open("corpus/attack/attack.txt", "w") as f:
        f.write("\n\n".join(out) + "\n")
    print(f"{len(out)} techniques -> corpus/attack/attack.txt")


if __name__ == "__main__":
    main()
