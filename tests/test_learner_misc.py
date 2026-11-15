# Unit tests for learner.py's pinUpload (must not require a CUDA backend for
# pin_memory) and PPO.loadState's policyTemperature handling (config wins on
# resume, with a warning on mismatch). Offline, CPU only.
# Usage: python tests/test_learner_misc.py
import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from learn.learner import pinUpload
from learn.ppo import PPO, PPOConfig

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print(f"FAIL: {name}")


# --- pinUpload -----------------------------------------------------------------

arr = np.arange(12, dtype=np.float32).reshape(3, 4)
cpu = torch.device("cpu")

# The regression: pin_memory() needs a CUDA backend, so a CPU-device run used to
# crash. Simulate a CUDA-less torch by making pin_memory raise unconditionally
def explodingPin(self):
    raise RuntimeError("aten::pin_memory is CUDA-only")


realPin = torch.Tensor.pin_memory
torch.Tensor.pin_memory = explodingPin
try:
    out = pinUpload(arr, cpu)
    check("pinUpload skips pinning on cpu", out.device.type == "cpu"
          and torch.equal(out, torch.from_numpy(arr)))
finally:
    torch.Tensor.pin_memory = realPin

check("plain cpu upload unaffected", torch.equal(pinUpload(arr, cpu), torch.from_numpy(arr)))

if torch.cuda.is_available():
    dev = torch.device("cuda")
    t = pinUpload(arr, dev)
    check("cuda upload lands on device with same values",
          t.device.type == "cuda" and torch.equal(t.cpu(), torch.from_numpy(arr)))

# --- PPO.loadState policyTemperature -------------------------------------------

def makePPO(temperature=1):
    cfg = PPOConfig()
    cfg.policy.layerSizes = [16, 16]
    cfg.critic.layerSizes = [16, 16]
    cfg.sharedHead.layerSizes = [16]
    cfg.useFP16 = False
    ppo = PPO(16, 4, cfg, torch.device("cpu"))
    ppo.cfg.policyTemperature = temperature
    return ppo


saved = makePPO(temperature=2).state()

fresh = makePPO(temperature=1)  # Resume where the user changed the config
out = io.StringIO()
with redirect_stdout(out):
    fresh.loadState(saved)
check("config temperature wins on resume", fresh.cfg.policyTemperature == 1)
check("temperature mismatch warns", "policyTemperature=2" in out.getvalue()
      and "keeping the configured 1" in out.getvalue())

same = makePPO(temperature=2)
out = io.StringIO()
with redirect_stdout(out):
    same.loadState(saved)
check("matching temperature stays silent",
      same.cfg.policyTemperature == 2 and "policyTemperature" not in out.getvalue())

legacy = makePPO(temperature=1)
legacyState = dict(saved)
del legacyState["policyTemperature"]  # Pre-temperature checkpoints
out = io.StringIO()
with redirect_stdout(out):
    legacy.loadState(legacyState)
check("save without temperature stays silent",
      legacy.cfg.policyTemperature == 1 and "policyTemperature" not in out.getvalue())

print(f"{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
