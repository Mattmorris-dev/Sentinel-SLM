#!/usr/bin/env bash
# autotune.sh — find the best Sentinel model design for YOUR machine and data.
#
# Trains every variant below from scratch for the same wall-clock time on the
# same training text, scores each on held-out text it never trained on
# (--eval: mean loss/char, lower is better), and keeps the winner.
#
#   ./autotune.sh TRAIN.txt HELDOUT.txt          run every variant not yet scored
#   MINUTES=30 ./autotune.sh ...                 time per variant (default 60)
#   LIMIT=2 ./autotune.sh ...                    stop after 2 variants (resume later)
#   ./autotune.sh --results                      show the leaderboard
#
# Output (in autotune/): results.tsv (leaderboard), best.bin + best.flags (the
# winning checkpoint and its compile flags). Re-running skips variants already
# scored, so it is safe to stop and resume. To continue training the winner:
#   gcc -O3 -march=native $(cat autotune/best.flags) -DCKPT_PATH='"autotune/best.bin"' \
#       -o sentinel-best main.c -lm -pthread && ./sentinel-best --train MORE.txt
#
# Pick HELDOUT text the model will never train on (e.g. a different year of
# CVEs), or the scores just reward memorising.
set -uo pipefail
cd "$(dirname "$0")"
DIR=autotune
mkdir -p "$DIR"
RES="$DIR/results.tsv"
table() { if command -v column >/dev/null; then column -t -s$'\t'; else tr '\t' ' '; fi; }

if [ "${1:-}" = "--results" ]; then
    [ -f "$RES" ] && sort -t$'\t' -k2 -g "$RES" | table || echo "no results yet"
    exit 0
fi
[ $# -ge 2 ] || { sed -n '2,20p' "$0"; exit 1; }
TRAIN="$1"; HELD="$2"
[ -f "$TRAIN" ] && [ -f "$HELD" ] || { echo "missing $TRAIN or $HELD"; exit 1; }
SECS=${TUNE_SECS:-$(( ${MINUTES:-60} * 60 ))}
THREADS="${SLM_THREADS:-$(nproc)}"
CC="${CC:-gcc}"; OPT="${OPT:--O3 -march=native}"

# name | compile flags | learning rate (suffix c = cosine decay).  Add or remove lines freely.
VARIANTS='
tiny-2L     | -DUSE_LN -DHIDDEN=256 -DEMBED=64 -DNUM_LAYERS=2 | 0.002
tiny-3L     | -DUSE_LN -DHIDDEN=256 -DEMBED=64 -DNUM_LAYERS=3 | 0.002
tiny-2L-lr4 | -DUSE_LN -DHIDDEN=256 -DEMBED=64 -DNUM_LAYERS=2 | 0.004
tiny-2L-cos4| -DUSE_LN -DHIDDEN=256 -DEMBED=64 -DNUM_LAYERS=2 | 0.004c
tiny-2L-s64 | -DUSE_LN -DHIDDEN=256 -DEMBED=64 -DNUM_LAYERS=2 -DSEQ_LEN=64 | 0.002
tiny-2L-s128| -DUSE_LN -DHIDDEN=256 -DEMBED=64 -DNUM_LAYERS=2 -DSEQ_LEN=128 | 0.002
small-2L    | -DUSE_LN -DHIDDEN=384 -DNUM_LAYERS=2            | 0.002
small-3L    | -DUSE_LN -DHIDDEN=384 -DNUM_LAYERS=3            | 0.002
mid-3L      | -DUSE_LN -DHIDDEN=512 -DNUM_LAYERS=3            | 0.002
'
[ -f "$RES" ] || printf 'variant\theldout\tsteps\tminutes\tflags\tlr\n' > "$RES"
best_score() { tail -n +2 "$RES" | sort -t$'\t' -k2 -g | head -1 | cut -f2; }

ran=0
echo "$VARIANTS" | while IFS='|' read -r name flags lr; do
    name="$(echo "$name" | xargs)"; flags="$(echo "$flags" | xargs)"; lr="$(echo "$lr" | xargs)"
    [ -n "$name" ] || continue
    if cut -f1 "$RES" | grep -qx "$name"; then echo "skip $name (already scored)"; continue; fi
    if [ -n "${LIMIT:-}" ] && [ "$ran" -ge "$LIMIT" ]; then echo "LIMIT reached — re-run to continue"; break; fi
    ran=$((ran+1))
    bin="$DIR/$name"; ck="$DIR/$name.bin"
    rm -f "$ck"
    echo "== $name: building"
    # shellcheck disable=SC2086
    $CC $OPT $flags -DCKPT_EVERY=100 -DCKPT_PATH="\"$ck\"" -o "$bin" main.c -lm -pthread || { echo "build failed"; continue; }
    echo "== $name: training ${MINUTES:-60} min on $THREADS threads"
    decay=""; case "$lr" in *c) decay=cosine; lr="${lr%c}" ;; esac
    # cosine needs a known run length: estimate it from a 60 s probe of this variant's speed
    epochs=100000000
    if [ -n "$decay" ]; then
        SLM_THREADS="$THREADS" SLM_EPOCHS=100000000 stdbuf -oL timeout -s KILL 60 "$bin" --train "$TRAIN" > "$DIR/$name.probe" 2>&1
        rm -f "$ck"
        p=$(grep -o 'iter *[0-9]*' "$DIR/$name.probe" | tail -1 | grep -o '[0-9]*$')
        epochs=$(( ${p:-1000} * SECS / 60 * 95 / 100 ))
    fi
    SLM_THREADS="$THREADS" SLM_LR="$lr" SLM_LR_DECAY="$decay" SLM_EPOCHS="$epochs" stdbuf -oL \
        timeout -s KILL "$SECS" "$bin" --train "$TRAIN" > "$DIR/$name.log" 2>&1
    steps=$(grep -o 'auto-saved checkpoint at iter [0-9]*' "$DIR/$name.log" | tail -1 | grep -o '[0-9]*$')
    score=$("$bin" --eval "$HELD" 2>/dev/null | grep -o 'loss/char = [0-9.]*' | grep -o '[0-9.]*$')
    [ -n "$score" ] || { echo "$name: no checkpoint saved (too slow for ${MINUTES:-60} min?)"; continue; }
    prev="$(best_score)"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$score" "${steps:-0}" "$((SECS/60))" "$flags" "$lr" >> "$RES"
    echo "== $name: held-out loss $score after ${steps:-0} steps"
    if [ -z "$prev" ] || awk "BEGIN{exit !($score < $prev)}"; then
        cp "$ck" "$DIR/best.bin"; echo "$flags" > "$DIR/best.flags"; echo "$lr" > "$DIR/best.lr"
        echo "   new best (was ${prev:-none})"
    fi
done
echo; echo "Leaderboard (lower is better):"
sort -t$'\t' -k2 -g "$RES" | table
