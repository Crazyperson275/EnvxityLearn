# Regression tests for Learner.load()'s checkpoint fallback: a corrupt models.pt
# must quarantine + fall back to the older checkpoint (not crash out of load()),
# an all-corrupt set must leave the learner completely fresh, and a config
# mismatch must still raise without quarantining. Real PPO saves throughout.
# Offline, CPU only. Usage: python tests/test_load_fallback.py
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from learn.learner import Learner
from learn.ppo import PPO, PPOConfig

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print(f"FAIL: {name}")


def makePPO(temperature=1):
    cfg = PPOConfig()
    cfg.policy.layerSizes = [16, 16]
    cfg.critic.layerSizes = [16, 16]
    cfg.sharedHead.layerSizes = [16]
    cfg.useFP16 = False
    ppo = PPO(16, 4, cfg, torch.device("cpu"))
    ppo.cfg.policyTemperature = temperature
    return ppo


def writeCheckpoint(root, ts, state=None, corruptModels=False):
    folder = os.path.join(root, str(ts))
    os.makedirs(folder, exist_ok=True)
    if corruptModels:
        with open(os.path.join(folder, "models.pt"), "wb") as f:
            f.write(b"this is not a torch archive, just truncated garbage bytes")
    else:
        torch.save(state if state is not None else makePPO().state(),
                   os.path.join(folder, "models.pt"))
    with open(os.path.join(folder, "stats.json"), "w") as f:
        json.dump({"totalTimesteps": ts, "totalIterations": ts // 10,
                   "runId": f"run{ts}"}, f)
    return folder


def makeLearner(checkpointFolder, ppo):
    learner = Learner.__new__(Learner)  # Skip the heavy __init__ (envs, actors)
    learner.cfg = SimpleNamespace(checkpointFolder=checkpointFolder, renderMode=False)
    learner.ppo = ppo
    learner.totalTimesteps = 0
    learner.totalIterations = 0
    learner.runId = ""
    learner.loadedCheckpoint = False
    learner.returnStat = None
    learner.versions = None
    learner.entropyController = None
    learner.klController = None
    return learner


tmp = tempfile.mkdtemp()
try:
    # --- (1) corrupt models.pt newest + valid older: falls back ----------------
    root = os.path.join(tmp, "checkpoints")
    os.makedirs(root)
    old = writeCheckpoint(root, 1000)
    new = writeCheckpoint(root, 2000, corruptModels=True)
    ppo = makePPO()
    calls = []
    realLoad = ppo.loadState
    ppo.loadState = lambda s: (calls.append(1), realLoad(s))[1]
    learner = makeLearner(root, ppo)
    out = io.StringIO()
    with redirect_stdout(out):
        learner.load()
    check("falls back to the older checkpoint",
          learner.loadedCheckpoint and learner.totalTimesteps == 1000
          and learner.totalIterations == 100 and learner.runId == "run1000" and len(calls) == 1)
    check("corrupt newest is quarantined (renamed)",
          not os.path.exists(new) and os.path.exists(new + "-corrupt"))
    check("older checkpoint left in place", os.path.exists(old))
    check("quarantine logs the exception", "unreadable" in out.getvalue())

    # --- (2) all corrupt: nothing applied, everything quarantined --------------
    root2 = os.path.join(tmp, "all-corrupt")
    os.makedirs(root2)
    a = writeCheckpoint(root2, 100, corruptModels=True)
    b = writeCheckpoint(root2, 200, corruptModels=True)
    ppo2 = makePPO()

    def mustNotLoad(_):
        raise AssertionError("loadState must not run when every checkpoint is corrupt")
    ppo2.loadState = mustNotLoad
    learner2 = makeLearner(root2, ppo2)
    out2 = io.StringIO()
    with redirect_stdout(out2):
        learner2.load()
    check("all-corrupt leaves the learner fresh",
          not learner2.loadedCheckpoint and learner2.totalTimesteps == 0
          and learner2.runId == "")
    check("all-corrupt prints the fresh-start message", "starting new model" in out2.getvalue())
    check("both corrupt checkpoints quarantined", not os.path.exists(a) and not os.path.exists(b))

    # --- (3) config mismatch still raises, without quarantining ----------------
    root3 = os.path.join(tmp, "mismatch")
    os.makedirs(root3)
    folder3 = writeCheckpoint(root3, 500, state=makePPO().state())
    ppo3 = makePPO()
    ppo3.cfg.policy.layerSizes = [32, 16]  # Different architecture than the save
    learner3 = makeLearner(root3, ppo3)
    raised = False
    try:
        learner3.load()
    except RuntimeError:
        raised = True
    check("config mismatch still raises", raised)
    check("mismatched checkpoint not quarantined", os.path.exists(folder3))

    # --- (4) known-good checkpoint loads through the new path ------------------
    root4 = os.path.join(tmp, "good")
    os.makedirs(root4)
    torch.manual_seed(101)
    srcState = makePPO().state()
    writeCheckpoint(root4, 3000, state=srcState)
    torch.manual_seed(999)
    ppo4 = makePPO()
    before = next(ppo4.models["policy"].parameters()).detach().clone().flatten()
    learner4 = makeLearner(root4, ppo4)
    with redirect_stdout(io.StringIO()):
        learner4.load()
    saved = next(iter(srcState["models"]["policy"].values())).flatten()
    now = next(ppo4.models["policy"].parameters()).detach().clone().flatten()
    check("known-good checkpoint loads (counters + flag)",
          learner4.loadedCheckpoint and learner4.totalTimesteps == 3000)
    check("saved weights actually applied", torch.equal(now, saved) and not torch.equal(before, saved))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
