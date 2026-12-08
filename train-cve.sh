#!/usr/bin/env bash
# train-cve.sh — fetch the newest CVEs and train Sentinel on them.
#
#   ./train-cve.sh            fetch + build training set + train + start Sentinel
#   NOTRAIN=1 ./train-cve.sh  only refresh the CVE corpus (for lookups)
#   STEPS=15000 (per chunk), MODEL=sentinel-mid.bin, HIDDEN=512
#
# Needs: git python3 jq gcc   (Debian/Pi: sudo apt install -y git python3 jq gcc)
# The corpus and checkpoints stay local — they are gitignored, never commit them.
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${MODEL:-sentinel-mid.bin}"
HIDDEN="${HIDDEN:-512}"
STEPS="${STEPS:-15000}"
BIN="./sentinel-${MODEL%.bin}"; BIN="${BIN/sentinel-sentinel-/sentinel-}"

for t in git python3 jq gcc; do
    command -v "$t" >/dev/null || { echo "missing: $t  (sudo apt install -y git python3 jq gcc)"; exit 1; }
done

if [ ! -x "$BIN" ] || [ main.c -nt "$BIN" ]; then
    echo "== building $BIN"
    gcc -O2 -DUSE_LN -DHIDDEN="$HIDDEN" -DCKPT_PATH="\"$MODEL\"" -o "$BIN" main.c -lm -pthread
fi

echo "== downloading the official CVE list and the CISA exploited list"
rm -rf cvelist kev
git clone -q --depth 1 https://github.com/CVEProject/cvelistV5 cvelist
git clone -q --depth 1 https://github.com/cisagov/kev-data kev
rm -rf corpus/cve_all
python3 -I cve2txt.py cvelist corpus/cve_all
mkdir -p corpus/cve_kev
jq -r '.vulnerabilities[] | "\(.cveID) KNOWN EXPLOITED (added \(.dateAdded))\nAffects: \(.vendorProject) \(.product)\nName: \(.vulnerabilityName)\nRansomware use: \(.knownRansomwareCampaignUse)\nAction: \(.requiredAction)\n\(.shortDescription)\n"' \
    kev/known_exploited_vulnerabilities.json > corpus/cve_kev/kev.txt
rm -rf cvelist kev
echo "   $(grep -c 'KNOWN EXPLOITED' corpus/cve_kev/kev.txt) actively exploited CVEs"

[ -n "${NOTRAIN:-}" ] && { echo "== corpus refreshed (NOTRAIN set, skipping training)"; exit 0; }

echo "== building training set: exploited list + critical CVEs from this year and last"
Y=$(date +%Y); P=$((Y-1))
{ cat corpus/cve_kev/kev.txt
  awk 'BEGIN{RS="";ORS="\n\n"} /CVSS: [0-9.]+ CRITICAL/' corpus/cve_all/cves-$P.txt corpus/cve_all/cves-$Y.txt 2>/dev/null
} > cve-train.txt
rm -f cvechunk-*.txt
split -b 830k -d cve-train.txt cvechunk- --additional-suffix=.txt
n=$(ls cvechunk-*.txt | wc -l)
echo "   $(du -h cve-train.txt | cut -f1) in $n chunks"

i=0
for c in cvechunk-*.txt; do
    i=$((i+1))
    [ -e "$c.done" ] && continue
    echo "== training chunk $i/$n (Ctrl-C is safe: it saves every 1000 steps)"
    steps=$(( $(stat -c %s "$c") / 32 )); [ "$steps" -gt "$STEPS" ] && steps=$STEPS   # a short last chunk gets fewer steps, not 100 passes
    SLM_THREADS="${SLM_THREADS:-$(nproc)}" SLM_EPOCHS="$steps" "$BIN" --train "$c" && touch "$c.done"
done
rm -f cvechunk-*.txt cvechunk-*.txt.done

echo "== done — starting Sentinel"
SLM_EPOCHS=0 exec "$BIN"
