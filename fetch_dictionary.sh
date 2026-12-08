#!/usr/bin/env bash
# fetch_dictionary.sh — a modern English dictionary for Sentinel, from Open English
# WordNet (CC BY 4.0, derived from Princeton WordNet; attribution in corpus/dictionary/LICENSE).
#   corpus/dictionary/dictionary.txt   one entry per word sense: "word (noun): definition. e.g. example"
#                                      -> exact definitions via chat ("define X", "what does X mean")
#   corpus/chat/define-chat.txt        "User: What does X mean? / Sentinel: ..." training turns
# Needs: git, python3 with PyYAML (pip install pyyaml).
set -uo pipefail
cd "$(dirname "$0")"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p corpus/dictionary corpus/chat
git clone -q --depth 1 https://github.com/globalwordnet/english-wordnet "$TMP/ewn" || { echo "clone failed"; exit 1; }
cp "$TMP"/ewn/LICENSE* corpus/dictionary/ 2>/dev/null
python3 -I - "$TMP/ewn/src/yaml" corpus/dictionary/dictionary.txt corpus/chat/define-chat.txt "${DICT_CHAT_MB:-4}" <<'EOF'
import glob, os, random, sys, yaml
src, out, chat, chat_mb = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
POS = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}
Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
senses = {}                                   # word -> [(pos, definition, example)]
for path in sorted(glob.glob(os.path.join(src, "*.yaml"))):
    name = os.path.basename(path)
    if name.startswith("entries-") or name.startswith("frames"):
        continue
    data = yaml.load(open(path, encoding="utf-8"), Loader=Loader) or {}
    for sid, s in data.items():
        if not isinstance(s, dict) or not s.get("definition"):
            continue
        d = s["definition"][0].strip()
        ex = (s.get("example") or [None])[0]
        if isinstance(ex, dict):
            ex = ex.get("text")
        pos = POS.get(s.get("partOfSpeech", ""), "word")
        for w in s.get("members", []):
            senses.setdefault(w, []).append((pos, d, ex))
n = 0
with open(out, "w", encoding="utf-8") as f:
    for w in sorted(senses, key=str.lower):
        for pos, d, ex in senses[w][:6]:
            f.write(f"{w} ({pos}): {d}." + (f" e.g. \"{ex}\"" if ex else "") + "\n")
            n += 1
# training turns: common single words first (more senses = more common), capped by size
words = [w for w in senses if w.isalpha() and w.islower() and len(w) > 2]
words.sort(key=lambda w: -len(senses[w]))
random.Random(5).shuffle(words[:20000])
size, turns = 0, 0
with open(chat, "w", encoding="utf-8") as c:
    for w in words:
        pos, d, ex = senses[w][0]
        art = "an" if pos[0] in "aeiou" else "a"
        reply = f"\"{w}\" is {art} {pos} meaning {d}."
        if ex:
            reply += f" For example: \"{ex}\"."
        if len(senses[w]) > 1:
            p2, d2, _ = senses[w][1]
            reply += f" It can also mean {d2}."
        t = f"User: What does {w} mean?\nSentinel: {reply}\n\n"
        c.write(t); size += len(t); turns += 1
        if size > chat_mb * 1e6:
            break
print(f"  {len(senses)} words, {n} senses -> {out}; {turns} training turns -> {chat}")
EOF
du -h corpus/dictionary/dictionary.txt corpus/chat/define-chat.txt
