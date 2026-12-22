#!/usr/bin/env python3
"""train_lora.py — LoRA fine-tune SmolLM2 on Sentinel's chat data (CPU is fine, GPU is faster).

  python3 finetune/train_lora.py BASE_DIR DATA_DIR OUT_DIR [--max-minutes M] [--resume STEP] [--init-lora DIR] [--lr LR] [--bf16] [--merge-only]
--resume continues a stopped run from OUT_DIR/lora at step STEP (the last saved step);
--resume auto reads that step from OUT_DIR/lora/step.txt (saved every 50 steps), or starts fresh.
--init-lora starts a new round from an earlier adapter (e.g. round 1's lora) instead of from scratch.
--bf16 keeps the frozen base in bfloat16 and runs the maths in it (about 1.6x faster on CPUs with AMX,
half the memory); the adapter trains in float32 and the final merge is done in float32.
Loss is computed on the assistant's reply only. Saves the merged model to OUT_DIR/merged
(convert with llama.cpp's convert_hf_to_gguf.py for llama.cpp / Raspberry Pi use).
"""
import json, math, os, random, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

base, data, out = sys.argv[1:4]
max_min = float(sys.argv[sys.argv.index("--max-minutes") + 1]) if "--max-minutes" in sys.argv else 1e9
torch.manual_seed(0); random.seed(0)
torch.set_num_threads(os.cpu_count() or 4)
BF16 = "--bf16" in sys.argv
tok = AutoTokenizer.from_pretrained(base)
if "--merge-only" in sys.argv:                # OUT_DIR/lora + base -> OUT_DIR/merged, in float32 so small changes aren't rounded away
    from peft import PeftModel
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    m = PeftModel.from_pretrained(m, os.path.join(out, "lora")).merge_and_unload()
    m.save_pretrained(os.path.join(out, "merged"), safe_serialization=True)
    tok.save_pretrained(os.path.join(out, "merged"))
    print("saved", os.path.join(out, "merged")); sys.exit(0)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16 if BF16 else torch.float32)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
RES = sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else "0"
if RES == "auto":                             # pick up from the last save, or start fresh if there is none
    sf = os.path.join(out, "lora", "step.txt")
    RES = open(sf).read().strip() if os.path.exists(sf) else "0"
START = int(RES)
INIT = sys.argv[sys.argv.index("--init-lora") + 1] if "--init-lora" in sys.argv else None
LR = float(sys.argv[sys.argv.index("--lr") + 1]) if "--lr" in sys.argv else 2e-4
if START:
    INIT = None                               # resuming: the saved adapter, not the starting one
    print(f"resuming at step {START}", flush=True)
if START or INIT:                             # continue a stopped run, or start a new round from an earlier adapter
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(os.path.join(INIT or os.path.join(out, "lora"), "adapter_model.safetensors")))
model.print_trainable_parameters()
MAXLEN = 640


def loss_of(ids, lab):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=BF16):
        return model(input_ids=ids[None], labels=lab[None]).loss


def encode(ex):
    msgs = ex["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = prompt + msgs[-1]["content"] + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(ids) > MAXLEN:                      # keep the reply: trim the facts in the middle of the prompt
        cut = len(ids) - MAXLEN
        if len(p_ids) - cut < 64:
            return None
        ids = ids[:len(p_ids) - cut - 16] + ids[len(p_ids) - 16:]
        p_len = len(p_ids) - cut
    else:
        p_len = len(p_ids)
    labels = [-100] * p_len + ids[p_len:]
    return torch.tensor(ids), torch.tensor(labels)


def load(path):
    return [e for e in (encode(json.loads(l)) for l in open(path)) if e]


train, ev = load(os.path.join(data, "train.jsonl")), load(os.path.join(data, "eval.jsonl"))
print(f"{len(train)} train / {len(ev)} eval examples")


def eval_loss():
    model.eval(); tot = n = 0
    with torch.no_grad():
        for ids, lab in ev:
            l = loss_of(ids, lab)
            k = int((lab != -100).sum()); tot += l.item() * k; n += k
    model.train()
    return tot / max(n, 1)


ACC = 8                                       # examples per optimizer step
steps = math.ceil(len(train) / ACC)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
# warmup (re-warm after a resume, since optimizer state is not saved), then cosine decay
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 30) * max(0.1, 0.5 * (1 + math.cos(math.pi * (i + START) / steps))))
print(f"eval loss before: {eval_loss():.4f}", flush=True)
random.shuffle(train)                         # same seed -> same order, so a resume skips seen examples
t0 = time.time(); model.train(); run = 0.0
for s in range(START, steps):
    batch = train[s * ACC:(s + 1) * ACC]
    for ids, lab in batch:
        loss = loss_of(ids, lab) / len(batch)
        loss.backward(); run += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad()
    if (s + 1) % 25 == 0:
        el = (time.time() - t0) / 60
        print(f"step {s+1}/{steps}  loss {run/25:.4f}  {el:.1f} min  (~{el/(s+1-START)*(steps-s-1):.0f} min left)", flush=True); run = 0.0
    if (s + 1) % 200 == 0 or s == steps - 1 or (time.time() - t0) / 60 > max_min:
        print(f"eval loss at step {s+1}: {eval_loss():.4f}", flush=True)
    if (s + 1) % 50 == 0 or s == steps - 1 or (time.time() - t0) / 60 > max_min:
        model.save_pretrained(os.path.join(out, "lora"))   # frequent saves: cloud containers can restart
        with open(os.path.join(out, "lora", "step.txt"), "w") as f:
            f.write(str(s + 1))
        if (time.time() - t0) / 60 > max_min:
            print("time limit reached"); break
if BF16:                                      # merge in a fresh process: two copies of the model may not fit in memory
    if s + 1 < steps:
        print("not finished: rerun with --resume auto"); sys.exit(0)
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, "-I", os.path.abspath(__file__), base, data, out, "--merge-only"])
merged = model.merge_and_unload()
merged.save_pretrained(os.path.join(out, "merged"), safe_serialization=True)
tok.save_pretrained(os.path.join(out, "merged"))
print("saved", os.path.join(out, "merged"))
