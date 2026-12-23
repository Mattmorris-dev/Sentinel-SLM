#!/usr/bin/env python3
"""Average several LoRA adapters exactly, without training.

  python3 finetune/blend_lora.py OUT_DIR LORA_DIR LORA_DIR [...]

Stacks the adapters into one of N times the rank, so that B*A is the mean of the
separate B*A products (averaging A and B on their own would not be). Writes
OUT_DIR/lora; then run train_lora.py BASE DATA OUT_DIR --merge-only.
"""
import json, os, sys

import torch
from safetensors.torch import load_file, save_file

out, dirs = sys.argv[1], sys.argv[2:]
n = len(dirs)
if n < 2:
    sys.exit(__doc__)
cfgs = [json.load(open(os.path.join(d, "adapter_config.json"))) for d in dirs]
if len({(c["r"], c["lora_alpha"], tuple(sorted(c["target_modules"]))) for c in cfgs}) != 1:
    sys.exit("the adapters have different shapes or settings")
w = [load_file(os.path.join(d, "adapter_model.safetensors")) for d in dirs]
if any(x.keys() != w[0].keys() for x in w):
    sys.exit("the adapters have different layers")

new = {}
for k in w[0]:
    if ".lora_A." in k:
        new[k] = torch.cat([x[k].float() for x in w], 0).contiguous()
    elif ".lora_B." in k:
        new[k] = torch.cat([x[k].float() / n for x in w], 1).contiguous()
    else:
        sys.exit("unexpected tensor " + k)

worst = 0.0                                   # check the result is the mean it claims to be
for k in new:
    if ".lora_A." in k:
        b = k.replace(".lora_A.", ".lora_B.")
        mean = sum(x[b].float() @ x[k].float() for x in w) / n
        worst = max(worst, (new[b] @ new[k] - mean).abs().max().item())
if worst > 1e-4:
    sys.exit("blend differs from the mean by %g" % worst)

cfg = cfgs[0]
cfg["r"] *= n
cfg["lora_alpha"] *= n                        # keeps the alpha / r scale the same
os.makedirs(os.path.join(out, "lora"), exist_ok=True)
save_file(new, os.path.join(out, "lora", "adapter_model.safetensors"), metadata={"format": "pt"})
json.dump(cfg, open(os.path.join(out, "lora", "adapter_config.json"), "w"), indent=2)
print("blended %d adapters, rank %d, largest error %g" % (n, cfg["r"], worst))
