import os

import torch


# Warm-starts a PPO from a previous run's models.pt (path to the file or its folder).
# Matching params copy wholesale; Linear/LayerNorm params whose shape changed
# (wider/narrower/deeper nets) copy their overlapping block, so old knowledge lands
# in the new net wherever it fits and everything else keeps its fresh init.
# Weights only: optimizer state, schedules and step counters are untouched, so the
# model starts with the old ideas but stays fully changable
def transferLoad(ppo, path):
    if os.path.isdir(path):
        path = os.path.join(path, "models.pt")
    srcModels = torch.load(path, map_location=ppo.device).get("models")

    with torch.no_grad():
        for name, model in ppo.models.items():
            src = srcModels.get(name)
            if src is None:
                print(f"Transfer '{name}': not in source, keeping fresh init")
                continue
            copied = total = 0
            for key, dst in model.state_dict().items():
                total += dst.numel()
                if key not in src:
                    continue
                source = src[key]
                if source.shape == dst.shape:
                    dst.copy_(source)
                    copied += dst.numel()
                elif source.ndim == dst.ndim:
                    overlap = tuple(slice(0, min(s, d)) for s, d in zip(source.shape, dst.shape))
                    dst[overlap].copy_(source[overlap])
                    copied += dst[overlap].numel()
            print(f"Transfer '{name}': {copied:,}/{total:,} elements ({100 * copied / total:.1f}%)")
