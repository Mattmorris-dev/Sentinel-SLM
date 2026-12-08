#!/usr/bin/env bash
# fetch_textbooks.sh — free, peer-reviewed university textbooks from OpenStax (Rice University)
# as clean plain text for training:  corpus/textbooks/<book>.txt
# Only books whose LICENSE is CC BY (commercial use allowed with attribution) are kept;
# NonCommercial (NC) books are skipped. Attribution: corpus/textbooks/ATTRIBUTION.txt
set -uo pipefail
cd "$(dirname "$0")"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
OUT=corpus/textbooks; mkdir -p "$OUT"
BOOKS="${BOOKS:-osbooks-foundations-information-systems osbooks-introduction-python-programming
osbooks-principles-data-science osbooks-workplace-software-skills osbooks-writing-guide
osbooks-college-success-bundle osbooks-introduction-philosophy osbooks-psychology
osbooks-introduction-sociology osbooks-american-government osbooks-us-history osbooks-world-history
osbooks-biology-bundle osbooks-astronomy osbooks-physics osbooks-contemporary-mathematics
osbooks-introduction-business osbooks-business-ethics osbooks-introduction-intellectual-property
osbooks-principles-economics-bundle osbooks-introduction-political-science osbooks-lifespan-development}"
: > "$OUT/ATTRIBUTION.txt"
for b in $BOOKS; do
    [ -s "$OUT/$b.txt" ] && { echo "  have $b"; echo "$b — OpenStax, Rice University, https://github.com/openstax/$b (Creative Commons Attribution)" >> "$OUT/ATTRIBUTION.txt"; continue; }
    git clone -q --depth 1 "https://github.com/openstax/$b" "$TMP/$b" 2>/dev/null || { echo "  skip $b (clone failed)"; continue; }
    lic=$(cat "$TMP/$b"/LICENSE* 2>/dev/null | head -40)
    if echo "$lic" | grep -qiE 'noncommercial|by-nc'; then echo "  skip $b (NonCommercial licence)"; rm -rf "$TMP/$b"; continue; fi
    if ! echo "$lic" | grep -qiE 'attribution|cc by|creativecommons.org/licenses/by/'; then echo "  skip $b (licence not CC BY)"; rm -rf "$TMP/$b"; continue; fi
    python3 -I - "$TMP/$b" "$OUT/$b.txt" <<'EOF'
import glob, os, re, sys
import xml.etree.ElementTree as ET
root, out = sys.argv[1:3]
NS = "{http://cnx.rice.edu/cnxml}"
SKIP = {"equation", "math", "table", "figure", "media", "image", "code", "exercise", "solution", "footnote"}
def text(el):
    if el.tag.replace(NS, "").split("}")[-1] in SKIP:
        return " "
    parts = [el.text or ""]
    for c in el:
        parts.append(text(c))
        parts.append(c.tail or "")
    return "".join(parts)
n = 0
with open(out, "w", encoding="utf-8") as o:
    for f in sorted(glob.glob(os.path.join(root, "modules", "*", "index.cnxml"))):
        try:
            doc = ET.parse(f).getroot()
        except ET.ParseError:
            continue
        title = doc.find(f"{NS}title")
        if title is not None and (title.text or "").strip():
            o.write(f"\n{title.text.strip()}\n\n")
        for el in doc.iter():
            tag = el.tag.replace(NS, "")
            if tag in ("para", "title") and el is not title:
                t = re.sub(r"\s+", " ", text(el)).strip()
                if len(t) > 40 and not re.search(r"[{}\\]{2,}", t):
                    o.write(t + "\n\n"); n += len(t)
print(f"  {os.path.basename(out)}: {n/1e6:.1f} MB")
EOF
    echo "$b — OpenStax, Rice University, https://github.com/openstax/$b ($(echo "$lic" | grep -oiE 'Creative Commons [A-Za-z0-9 .-]*' | head -1))" >> "$OUT/ATTRIBUTION.txt"
    rm -rf "$TMP/$b"
done

echo "== NIST SP 800-53 rev5 security controls (US government work, public domain)"
git clone -q --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/oscal-content "$TMP/oscal" \
 && git -C "$TMP/oscal" sparse-checkout set nist.gov/SP800-53/rev5/json \
 && python3 -I - "$TMP/oscal/nist.gov/SP800-53/rev5/json/NIST_SP-800-53_rev5_catalog.json" "$OUT/nist-800-53.txt" <<'EOF2'
import json, re, sys
cat = json.load(open(sys.argv[1]))["catalog"]
out = open(sys.argv[2], "w", encoding="utf-8"); n = 0
def prose(parts, kinds):
    t = []
    for p in parts or []:
        if p.get("name") in kinds and p.get("prose"):
            t.append(p["prose"])
        t += prose(p.get("parts"), kinds)
    return t
def ctl(c, fam):
    global n
    if any(p.get("name") == "status" and p.get("value") == "withdrawn" for p in c.get("props", [])):
        return
    stmt = " ".join(prose(c.get("parts"), {"statement", "item"}))
    guide = " ".join(prose(c.get("parts"), {"guidance"}))
    stmt = re.sub(r"\{\{[^}]*\}\}", "[organization-defined value]", stmt)
    if guide:
        t = f"{c['id'].upper()} {c['title']} ({fam})\nControl: {stmt}\nGuidance: {guide}\n\n"
        out.write(t); n += len(t)
    for e in c.get("controls", []):
        ctl(e, fam)
for g in cat["groups"]:
    for c in g.get("controls", []):
        ctl(c, g["title"])
print(f"  nist-800-53.txt: {n/1e6:.1f} MB")
EOF2
echo "NIST SP 800-53 Rev. 5 — National Institute of Standards and Technology (public domain, US government work)" >> "$OUT/ATTRIBUTION.txt"

echo "== Dive into Deep Learning (CC BY-SA 4.0)"
git clone -q --depth 1 https://github.com/d2l-ai/d2l-en "$TMP/d2l" && {
    find "$TMP/d2l" -name '*.md' -path '*chapter_*' -print0 | sort -z | xargs -0 cat \
      | awk '/^```/{c=!c; next} /^:/{next} !c && !/^\|/ && !/^!\[/' \
      | sed -E 's/:(cite|numref|eqref|ref|label|width|begin_tab|end_tab)[:`][^` ]*`?//g; s/\$[^$]*\$//g; s/\[([^]]*)\]\([^)]*\)/\1/g; s/[*`]//g' \
      | awk 'BEGIN{RS=""} {gsub(/\n/," "); gsub(/  +/," "); if (length($0) > 80 && $0 !~ /^#/) print $0 "\n"}' > "$OUT/d2l.txt"
    echo "  d2l.txt: $(du -h "$OUT/d2l.txt" | cut -f1)"
    echo "Dive into Deep Learning — Zhang, Lipton, Li, Smola (CC BY-SA 4.0), https://github.com/d2l-ai/d2l-en" >> "$OUT/ATTRIBUTION.txt"; }
du -sh "$OUT"
