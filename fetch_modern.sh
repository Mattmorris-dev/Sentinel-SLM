#!/usr/bin/env bash
# fetch_modern.sh — modern English for Sentinel (today's words, not 1890s novels):
#   corpus/modern/dolly-chat.txt   Databricks Dolly 15k: 15,000 human-written questions + answers
#                                  on everyday topics (CC BY-SA 3.0), as "User: / Sentinel:" turns
#   corpus/modern/mdn.txt          MDN Web Docs prose: modern web/tech English (CC BY-SA 2.5)
#   corpus/modern/ghdocs.txt       GitHub Docs prose: modern software/workflow English (CC BY 4.0)
# Sizes are capped (MODERN_MB per docs source, default 5).
set -uo pipefail
cd "$(dirname "$0")"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p corpus/modern
CAP=$(( ${MODERN_MB:-5} * 1000000 ))

echo "== Dolly 15k"
DOLLY_SHA=2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec
curl -sfL -o "$TMP/dolly.jsonl" \
  https://media.githubusercontent.com/media/jzweber/SLM/HEAD/extra_datasets/databricks-dolly-15k.jsonl
if [ "$(sha256sum "$TMP/dolly.jsonl" | cut -c1-64)" = "$DOLLY_SHA" ]; then
    python3 -I - "$TMP/dolly.jsonl" corpus/modern/dolly-chat.txt <<'EOF'
import json, sys
src, out = sys.argv[1:3]
n = 0
with open(out, "w", encoding="utf-8") as o:
    for line in open(src, encoding="utf-8"):
        d = json.loads(line)
        q = " ".join(d["instruction"].split())
        ctx = " ".join(d.get("context", "").split())
        a = " ".join(d["response"].split())
        if not q or not a:
            continue
        if ctx and len(ctx) < 600:
            q = f"{q} ({ctx})"
        o.write(f"User: {q}\nSentinel: {a}\n\n")
        n += 1
print(f"  {n} conversations")
EOF
else
    echo "  Dolly download failed or checksum mismatch — skipped"
fi

prose() {   # markdown dir -> plain prose paragraphs, capped
    find "$1" -name '*.md' -print0 | sort -z | xargs -0 cat 2>/dev/null \
      | awk '/^```/{c=!c; next} /^---$/{fm=!fm; next} !c && !fm && !/^[|<{!#>]/ && !/^ *[-*] *$/' \
      | sed -E 's/\{\{[^}]*\}\}//g; s/\[([^]]*)\]\([^)]*\)/\1/g; s/[*`_]//g; s/<[^>]*>//g' \
      | awk 'BEGIN{RS=""} {gsub(/\n/," "); gsub(/  +/," "); if (length($0) > 80) print $0 "\n"}' \
      | head -c "$CAP"
}

echo "== MDN Web Docs"
git clone -q --depth 1 --filter=blob:none --sparse https://github.com/mdn/content "$TMP/mdn" \
  && git -C "$TMP/mdn" sparse-checkout set files/en-us/learn_web_development files/en-us/web/security files/en-us/glossary \
  && prose "$TMP/mdn/files/en-us" > corpus/modern/mdn.txt && echo "  $(du -h corpus/modern/mdn.txt | cut -f1)"

echo "== GitHub Docs"
git clone -q --depth 1 --filter=blob:none --sparse https://github.com/github/docs "$TMP/ghd" \
  && git -C "$TMP/ghd" sparse-checkout set content/get-started content/code-security content/authentication \
  && prose "$TMP/ghd/content" > corpus/modern/ghdocs.txt && echo "  $(du -h corpus/modern/ghdocs.txt | cut -f1)"

du -sh corpus/modern
