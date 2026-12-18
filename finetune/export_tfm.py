#!/usr/bin/env python3
"""export_tfm.py — pack a Llama-style Hugging Face model (SmolLM2 360M / 1.7B, fine-tuned or not)
into Sentinel's own .tfm file, which main.c runs in pure C (no llama.cpp needed).

  python3 finetune/export_tfm.py HF_MODEL_DIR OUT.tfm [--seq 2048]

Layout (little-endian):
  header: magic 'STF1', i32 dim, hidden, n_layers, n_heads, n_kv_heads, vocab, max_seq, group_size,
          f32 rope_theta, rms_eps, i64 tokenizer_offset
  f32 norms: rms_att[L*dim], rms_ffn[L*dim], rms_final[dim]
  Q8 tensors (int8 values, then f32 scale per group of 64): tok_emb, then per layer
          wq, wk, wv, wo, w_gate, w_down, w_up  (+ lm_head when embeddings are not tied)
  tokenizer: i32 n_vocab, per token i32 len + raw bytes; i32 n_merges, per merge i32 a, b, merged
"""
import glob, json, os, struct, sys
import numpy as np
import torch
from safetensors.torch import load_file

src, out = sys.argv[1], sys.argv[2]
seq = int(sys.argv[sys.argv.index("--seq") + 1]) if "--seq" in sys.argv else 2048
GS = 64
cfg = json.load(open(os.path.join(src, "config.json")))
assert cfg.get("model_type") == "llama", "only Llama-style models are supported"
W = {}
for f in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    W.update(load_file(f))
dim, hid, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
nh, nkv, V = cfg["num_attention_heads"], cfg.get("num_key_value_heads", cfg["num_attention_heads"]), cfg["vocab_size"]
tied = "lm_head.weight" not in W or cfg.get("tie_word_embeddings", False)
assert dim % GS == 0 and hid % GS == 0


def t(name):
    return W[name].to(torch.float32).numpy()


def q8(a, f):
    a = a.reshape(-1, GS)
    s = np.abs(a).max(axis=1) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.round(a / s[:, None]), -127, 127).astype(np.int8)
    f.write(q.tobytes())
    f.write(s.astype(np.float32).tobytes())


with open(out, "wb") as f:
    f.write(b"STF1")
    f.write(struct.pack("<8i", dim, hid, L, nh, nkv, V, seq, GS))
    f.write(struct.pack("<2f", float(cfg.get("rope_theta", 10000.0)), float(cfg.get("rms_norm_eps", 1e-5))))
    tok_off_pos = f.tell()
    f.write(struct.pack("<q", 0))
    f.write(struct.pack("<i", 0 if tied else 1))
    p = "model.layers.{}."
    f.write(np.concatenate([t(p.format(l) + "input_layernorm.weight") for l in range(L)]).tobytes())
    f.write(np.concatenate([t(p.format(l) + "post_attention_layernorm.weight") for l in range(L)]).tobytes())
    f.write(t("model.norm.weight").tobytes())
    q8(t("model.embed_tokens.weight"), f)
    for l in range(L):
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.down_proj", "mlp.up_proj"):
            q8(t(p.format(l) + n + ".weight"), f)
        print(f"\rlayer {l + 1}/{L}", end="", flush=True)
    if not tied:
        q8(t("lm_head.weight"), f)
    # ---- tokenizer (byte-level BPE) ----
    tok_off = f.tell()
    tj = json.load(open(os.path.join(src, "tokenizer.json")))
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    vocab = tj["model"]["vocab"]
    toks = [b""] * V
    for s, i in vocab.items():
        toks[i] = bytes(u2b[ch] for ch in s)
    for a in tj.get("added_tokens", []):
        toks[a["id"]] = a["content"].encode("utf-8")
    f.write(struct.pack("<i", V))
    for b in toks:
        f.write(struct.pack("<i", len(b)) + b)
    merges = tj["model"]["merges"]
    rows = []
    for m in merges:
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        if a in vocab and b in vocab and a + b in vocab:
            rows.append((vocab[a], vocab[b], vocab[a + b]))
    f.write(struct.pack("<i", len(rows)))
    f.write(np.array(rows, dtype=np.int32).tobytes())
    f.seek(tok_off_pos)
    f.write(struct.pack("<q", tok_off))
print(f"\nwrote {out}: dim {dim}, {L} layers, {nh}/{nkv} heads, vocab {V}, {os.path.getsize(out) / 1e6:.0f} MB")
