#!/usr/bin/env bash
# fetch_language.sh — build Sentinel's "talking" corpus (everything public domain / open):
#   corpus/english/     20 classic books from Project Gutenberg (GITenberg mirrors): everyday English + dialogue
#   corpus/defense/     OWASP Cheat Sheets (how to build secure systems)
#   corpus/attack/      MITRE ATT&CK techniques + mitigations (plain text)
#   corpus/chat/        generated "User: / Sentinel:" conversations from ATT&CK, OWASP and the CVE corpus
# Then:  python3 make_mix.py   -> shuffled training chunks mixing all of it.
set -uo pipefail
cd "$(dirname "$0")"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p corpus/english corpus/defense corpus/attack corpus/chat

BOOKS="The-Adventures-of-Sherlock-Holmes_1661 Adventures-of-Huckleberry-Finn_76 Pride-and-Prejudice_1342
Around-the-World-in-80-Days_103 Frankenstein_84 Dubliners_2814 Aesop-s-Fables--a-new-translation_11339
The-Importance-of-Being-Earnest--A-Trivial-Comedy-for-Serious-People_844 Jane-Eyre_1260
Alice-s-Adventures-in-Wonderland_11 The-Time-Machine_35 A-Christmas-Carol_46 The-Phantom-of-the-Opera_175
The-Great-Gatsby_64317 Twenty-Thousand-Leagues-under-the-Sea_164 Crime-and-Punishment_2554
The-Elements-of-Style_37134 The-Count-of-Monte-Cristo_1184 The-Mysterious-Island_1268
The-Extraordinary-Adventures-of-Arsene-Lupin-Gentleman-Burglar_6133"
echo "== books"
for b in $BOOKS; do
    [ -s "corpus/english/$b.txt" ] && continue
    git clone -q --depth 1 "https://github.com/GITenberg/$b" "$TMP/$b" 2>/dev/null || { echo "  skip $b"; continue; }
    f=$(find "$TMP/$b" -maxdepth 2 -name '*.txt' -size +20k -printf '%s %p\n' | sort -rn | head -1 | cut -d' ' -f2-)
    [ -n "$f" ] || continue
    # keep only the book text between the Gutenberg START/END markers; unwrap lines into paragraphs
    awk '/\*\*\* ?START OF/{on=1; next} /\*\*\* ?END OF/{on=0} on' "$f" | tr -d '\r' \
      | awk 'BEGIN{RS=""} {gsub(/\n/," "); gsub(/  +/," "); if (length($0) > 40) print $0 "\n"}' > "corpus/english/$b.txt"
    echo "  $b: $(du -h "corpus/english/$b.txt" | cut -f1)"
    rm -rf "$TMP/$b"
done

echo "== OWASP Cheat Sheets"
git clone -q --depth 1 https://github.com/OWASP/CheatSheetSeries "$TMP/owasp" && {
    for f in "$TMP"/owasp/cheatsheets/*.md; do
        # drop code blocks, tables, images and link-only lines; keep prose
        awk '/^```/{c=!c; next} !c && !/^\|/ && !/^!\[/ {print}' "$f" \
          | sed -E 's/\[([^]]*)\]\([^)]*\)/\1/g; s/[*`]//g' > "corpus/defense/$(basename "$f" .md).txt"
    done
    echo "  $(ls corpus/defense | wc -l) cheat sheets"; }

echo "== MITRE ATT&CK"
curl -sfL https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json -o "$TMP/attack.json" && {
    python3 -I - "$TMP/attack.json" corpus/attack/attack.txt corpus/chat/attack-chat.txt <<'EOF'
import json, re, sys
src, out, chat = sys.argv[1:4]
objs = json.load(open(src))["objects"]
clean = lambda t: re.sub(r"\(Citation:[^)]*\)", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t or "")).replace("<code>", "").replace("</code>", "").strip()
live = [o for o in objs if not o.get("revoked") and not o.get("x_mitre_deprecated")]
byid = {o["id"]: o for o in live}
tech = {o["id"]: o for o in live if o["type"] == "attack-pattern"}
mitig = {}
for r in live:
    if r["type"] == "relationship" and r.get("relationship_type") == "mitigates" and r["target_ref"] in tech and r["source_ref"] in byid:
        mitig.setdefault(r["target_ref"], []).append((byid[r["source_ref"]]["name"], clean(r.get("description"))))
first = lambda t, n=3: " ".join(re.split(r"(?<=[.!?])\s+", t)[:n])
with open(out, "w") as f, open(chat, "w") as c:
    for tid, t in tech.items():
        ext = next((e["external_id"] for e in t.get("external_references", []) if e.get("source_name") == "mitre-attack"), "")
        d = clean(t.get("description"))
        f.write(f"{ext} {t['name']}\n{d}\n")
        for name, md in mitig.get(tid, []):
            f.write(f"Mitigation ({name}): {md}\n")
        f.write("\n")
        c.write(f"User: What is {t['name']}?\nSentinel: {first(d)}\n\n")
        if mitig.get(tid):
            tips = " ".join(f"{n}: {first(md, 1)}" for n, md in mitig[tid][:3])
            c.write(f"User: How do I defend against {t['name'].lower()}?\nSentinel: {tips}\n\n")
print(f"  {len(tech)} techniques")
EOF
}

echo "== CVE conversations"
if ls corpus/cve_exploited/*.txt >/dev/null 2>&1; then
    python3 -I - corpus/cve_exploited/cve_exploited.txt corpus/chat/cve-chat.txt <<'EOF'
import re, sys
src, out = sys.argv[1:3]
n = 0
with open(out, "w") as o:
    for e in open(src, encoding="utf-8").read().split("\n\n"):
        lines = e.strip().split("\n")
        if not lines or not lines[0].startswith("CVE-"):
            continue
        cid = lines[0].split()[0]
        f = {k: v for k, v in (l.split(": ", 1) for l in lines[1:] if ": " in l)}
        desc = next((l for l in lines[1:] if ": " not in l[:20]), "")
        if not desc:
            continue
        sent = re.split(r"(?<=[.!?])\s+", desc)[0]
        parts = [f"{cid} is a vulnerability" + (f" in {f['Affects'].split(';')[0]}" if f.get("Affects", "n/a n/a") != "n/a n/a" else "") + "."]
        parts.append(sent)
        if f.get("CVSS"):
            parts.append(f"It is rated {f['CVSS']}.")
        if any("in the wild" in l for l in lines):
            parts.append("Attackers have exploited it in the wild, so patch it first.")
        elif any(l.startswith("Public exploit") for l in lines):
            parts.append("Public exploit code exists, so patch it quickly.")
        o.write(f"User: What is {cid}?\nSentinel: {' '.join(parts)}\n\n")
        n += 1
print(f"  {n} CVE conversations")
EOF
fi
du -sh corpus/english corpus/defense corpus/attack corpus/chat
