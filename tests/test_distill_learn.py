# Unit tests for distillLearn's teacher-target caching: the cached path must
# produce the same losses as the per-epoch recompute reference below (copied
# verbatim from the pre-caching distillLearn; same seed -> same permutations,
# and linear layers are row-independent on CPU, so per-row teacher outputs
# match exactly), teacher outputs must be batch-composition invariant, and the
# low-memory fallback must still train identically.
# Offline, CPU only. Usage: python tests/test_distill_learn.py
import copy
import io
import os
import sys
from contextlib import redirect_stdout

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import learn.distill as distill
from learn.ppo import PPO, PPOConfig

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print(f"FAIL: {name}")


ROWS, OBS, ACTIONS = 32, 8, 4


def makePPO(seed):
    torch.manual_seed(seed)
    cfg = PPOConfig()
    cfg.policy.layerSizes = [8, 8]
    cfg.critic.layerSizes = [8, 8]
    cfg.sharedHead.layerSizes = [8]
    cfg.useFP16 = False
    cfg.miniBatchSize = 8
    return PPO(OBS, ACTIONS, cfg, torch.device("cpu"))


teacher = makePPO(1)
student = makePPO(2)
torch.manual_seed(3)
obs = torch.randn(ROWS, OBS)
masks = torch.rand(ROWS, ACTIONS) > 0.2  # Mostly-enabled, like real lookup-table masks

snapshot = copy.deepcopy(student.state())  # Both runs start from identical weights


def referenceDistill(ppo, teacherPpo, exp_obs, exp_masks, epochs, valueWeight):
    # The pre-caching distillLearn, verbatim (minus report plumbing)
    firstSums = {"action": 0, "match": 0}
    firstMinibatches = 0
    for epoch in range(epochs):
        order = torch.randperm(len(exp_obs), device=ppo.device)
        for mb in order.split(ppo.cfg.miniBatchSize):
            with torch.no_grad():
                tProbs = teacherPpo.policyProbs(exp_obs[mb], exp_masks[mb])
                tValues = teacherPpo.values(exp_obs[mb])

            sProbs = ppo.policyProbs(exp_obs[mb], exp_masks[mb])
            sValues = ppo.values(exp_obs[mb])

            actionLoss = (tProbs * (tProbs.log() - sProbs.log())).sum(-1).mean()
            valueLoss = torch.nn.functional.mse_loss(sValues.float(), tValues.float())
            loss = actionLoss + valueWeight * valueLoss
            ppo.scaler.scale(loss).backward()

            for optim in ppo.optims.values():
                ppo.scaler.unscale_(optim)
            for model in ppo.models.values():
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            for optim in ppo.optims.values():
                ppo.scaler.step(optim)
                optim.zero_grad()
            ppo.scaler.update()

            with torch.no_grad():
                match = (sProbs.argmax(-1) == tProbs.argmax(-1)).float().mean()
                if epoch == 0:
                    firstSums["action"] += actionLoss.detach()
                    firstSums["match"] += match
                    firstMinibatches += 1
    return (firstSums["action"] / firstMinibatches).item(), (firstSums["match"] / firstMinibatches).item()


# (a) cached path == per-epoch reference
torch.manual_seed(42)
outA = io.StringIO()
with redirect_stdout(outA):
    firstActionA, firstMatchA = distill.distillLearn(
        student, teacher, obs, masks, 2, 0.5, {})
check("cached path takes the precompute branch (no fallback message)",
      "recomputing" not in outA.getvalue())

student.loadState(copy.deepcopy(snapshot))
torch.manual_seed(42)
refAction, refMatch = referenceDistill(student, teacher, obs, masks, 2, 0.5)
check("epoch-0 action loss matches the per-epoch reference",
      abs(firstActionA - refAction) < 1e-6)
check("epoch-0 argmax match matches the per-epoch reference",
      abs(firstMatchA - refMatch) < 1e-6)

# (b) the property the cache relies on: teacher outputs don't depend on how the
# rows are batched (full-batch forward vs shuffled minibatch forwards)
with torch.no_grad():
    fullProbs = teacher.policyProbs(obs, masks)
    fullValues = teacher.values(obs)
    chunkedProbs = torch.empty_like(fullProbs)
    chunkedValues = torch.empty_like(fullValues)
    for mb in torch.randperm(ROWS).split(8):
        chunkedProbs[mb] = teacher.policyProbs(obs[mb], masks[mb])
        chunkedValues[mb] = teacher.values(obs[mb])
check("teacher probs are batch-composition invariant",
      torch.allclose(fullProbs, chunkedProbs, rtol=1e-5, atol=1e-7))
check("teacher values are batch-composition invariant",
      torch.allclose(fullValues, chunkedValues, rtol=1e-5, atol=1e-7))

# (c) forced low-memory budget -> the fallback branch, same numbers
student.loadState(copy.deepcopy(snapshot))
realBudget = distill.teacherTargetBudget
distill.teacherTargetBudget = lambda ppo: 0
try:
    torch.manual_seed(42)
    outC = io.StringIO()
    with redirect_stdout(outC):
        firstActionC, firstMatchC = distill.distillLearn(
            student, teacher, obs, masks, 2, 0.5, {})
finally:
    distill.teacherTargetBudget = realBudget
check("zero budget takes the recompute branch", "recomputing" in outC.getvalue())
check("fallback losses match the cached path",
      abs(firstActionC - firstActionA) < 1e-6 and abs(firstMatchC - firstMatchA) < 1e-6)

print(f"{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
