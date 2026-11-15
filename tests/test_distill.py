# Tests the distillation transfer pieces: loadTeacher validation and round trip,
# the cross-team-size obs adapter, and distillLearn actually converging toward the
# teacher (same size and through the adapter). Pure torch/numpy, no env.
# Run: python tests/test_distill.py
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from learn.distill import (ADV_HEADER_SIZE, ADV_PLAYER_BLOCK, TeacherPull, distillLearn,
                           loadTeacher, makeObsAdapter, transferPullWeightAt)
from learn.metrics import Report
from learn.ppo import PPO, PPOConfig


obsSize, numActions = 16, 8
# AdvancedObs shapes: 1v1 = 51 + 2*29, 2v2 = 51 + 4*29
obs1v1 = ADV_HEADER_SIZE + 2 * ADV_PLAYER_BLOCK
obs2v2 = ADV_HEADER_SIZE + 4 * ADV_PLAYER_BLOCK


def makePPO(lr, obs=obsSize):
    cfg = PPOConfig()
    cfg.policy.layerSizes = [16, 16]
    cfg.critic.layerSizes = [16, 16]
    cfg.sharedHead.layerSizes = [16]
    cfg.policyLR = cfg.criticLR = lr
    cfg.useFP16 = False
    return PPO(obs, numActions, cfg, torch.device("cpu"))


def expectRuntimeError(fn, what):
    try:
        fn()
    except RuntimeError as e:
        assert what in str(e), f"error message lacks '{what}':\n{e}"
        return
    raise AssertionError(f"expected RuntimeError containing '{what}'")


def testLoadTeacherValidation(folder):
    path = os.path.join(folder, "models.pt")
    torch.save(makePPO(1e-3).state(), path)

    expectRuntimeError(
        lambda: loadTeacher(path, numActions + 1, torch.device("cpu")),
        "different action space")
    # Flat teacher vs attention env (and the reverse) is an obs-builder mismatch
    expectRuntimeError(
        lambda: loadTeacher(path, numActions, torch.device("cpu"), 4, 4),
        "obs layout")
    print("validation errors: OK")


def testLoadTeacherRoundTrip(folder):
    path = os.path.join(folder, "models.pt")
    teacher = makePPO(1e-3)
    torch.save(teacher.state(), path)

    # No stats.json next to it: warned, returns None
    loaded, returnStat = loadTeacher(path, numActions, torch.device("cpu"))
    assert returnStat is None

    obs = torch.randn(64, obsSize)
    masks = torch.ones(64, numActions, dtype=torch.bool)
    assert torch.allclose(teacher.policyProbs(obs, masks), loaded.policyProbs(obs, masks), atol=1e-6)
    assert torch.allclose(teacher.values(obs), loaded.values(obs), atol=1e-5)

    # stats.json present: its returnStat comes back out
    stats = {"returnStat": {"mean": 1.5, "var": 4.0, "count": 123}}
    with open(os.path.join(folder, "stats.json"), "w") as f:
        json.dump(stats, f)
    _, returnStat = loadTeacher(path, numActions, torch.device("cpu"))
    assert returnStat == stats["returnStat"]
    print("round trip: OK")


def testObsAdapter():
    # Same size -> no adapter
    assert makeObsAdapter(obs2v2, 4, obs2v2) is None

    adapter = makeObsAdapter(obs2v2, 4, obs1v1)
    obs = np.random.randn(32, obs2v2).astype(np.float32)

    # Header leads with the ball pos; opponent blocks lead with their car pos.
    # Place both opponents on the x axis, the second nearer the ball
    obs[:, :3] = 0
    obs[:, ADV_HEADER_SIZE + ADV_PLAYER_BLOCK:] = 0  # zero both opponent blocks
    oppStart = ADV_HEADER_SIZE + 2 * ADV_PLAYER_BLOCK
    obs[:, oppStart:oppStart + 3] = np.array([5, 0, 0])   # opponent 0, far
    obs[:, oppStart + ADV_PLAYER_BLOCK:oppStart + ADV_PLAYER_BLOCK + 3] = np.array([1, 0, 0])  # near

    projected = adapter.projectNumpy(obs)
    assert projected.shape == (32, obs1v1)
    # Header and self block pass through untouched, nearest opponent appended
    assert np.allclose(projected[:, :ADV_HEADER_SIZE], obs[:, :ADV_HEADER_SIZE])
    assert np.allclose(
        projected[:, ADV_HEADER_SIZE:ADV_HEADER_SIZE + ADV_PLAYER_BLOCK],
        obs[:, ADV_HEADER_SIZE:ADV_HEADER_SIZE + ADV_PLAYER_BLOCK])
    assert np.allclose(projected[:, -ADV_PLAYER_BLOCK:],
                       obs[:, oppStart + ADV_PLAYER_BLOCK:oppStart + 2 * ADV_PLAYER_BLOCK])

    # Torch and numpy projections agree on random obs
    tObs = torch.randn(32, obs2v2)
    assert torch.allclose(
        adapter.projectTorch(tObs),
        torch.from_numpy(adapter.projectNumpy(tObs.numpy())), atol=1e-6)

    # Shape mismatches are errors, not silent garbage
    expectRuntimeError(lambda: makeObsAdapter(obs2v2, 4, 120), "1v1 obs")
    expectRuntimeError(lambda: makeObsAdapter(160, 4, obs1v1), "AdvancedObs layout")
    print("obs adapter: OK")


def testDistillLearnConverges():
    torch.manual_seed(0)
    teacher = makePPO(1e-3)
    student = makePPO(3e-3)

    obs = torch.randn(512, obsSize)
    masks = torch.ones(512, numActions, dtype=torch.bool)
    masks[:, -1] = False  # exercise action masking on both sides

    initialAction, initialMatch = distillLearn(student, teacher, obs, masks, 1, 1, None)
    finalAction = finalMatch = None
    for _ in range(50):
        finalAction, finalMatch = distillLearn(student, teacher, obs, masks, 1, 1, None)

    # Margins, not just direction: same architecture + 50 epochs should land far
    assert finalAction < 0.5 * initialAction, \
        f"action loss {initialAction:.4f} -> {finalAction:.4f} (wanted < 50%)"
    assert finalMatch > initialMatch + 0.1, \
        f"argmax match {initialMatch:.3f} -> {finalMatch:.3f} (wanted > +0.1)"
    print(f"convergence: OK (action loss {initialAction:.4f} -> {finalAction:.4f}, "
          f"argmax match {initialMatch:.3f} -> {finalMatch:.3f})")


def testCrossSizeDistillConverges():
    torch.manual_seed(0)
    teacher = makePPO(1e-3, obs1v1)
    student = makePPO(3e-3, obs2v2)
    adapter = makeObsAdapter(obs2v2, 4, obs1v1)

    obs = torch.randn(512, obs2v2)
    masks = torch.ones(512, numActions, dtype=torch.bool)

    initialAction, initialMatch = distillLearn(student, teacher, obs, masks, 1, 1, None, adapter)
    finalAction = finalMatch = None
    for _ in range(60):
        finalAction, finalMatch = distillLearn(student, teacher, obs, masks, 1, 1, None, adapter)

    assert finalAction < 0.5 * initialAction, \
        f"action loss {initialAction:.4f} -> {finalAction:.4f} (wanted < 50%)"
    assert finalMatch > initialMatch + 0.1, \
        f"argmax match {initialMatch:.3f} -> {finalMatch:.3f} (wanted > +0.1)"
    print(f"cross-size convergence: OK (action loss {initialAction:.4f} -> {finalAction:.4f}, "
          f"argmax match {initialMatch:.3f} -> {finalMatch:.3f})")


def testTransferPullWeightAt():
    from types import SimpleNamespace
    def Cfg(w, e, s):
        return SimpleNamespace(transferPullWeight=w, transferPullEndWeight=e, transferPullSteps=s)
    def close(a, b):
        return abs(a - b) < 1e-12

    assert close(transferPullWeightAt(Cfg(1, 0, 100), 0, 0), 1)        # start weight at the anchor
    assert close(transferPullWeightAt(Cfg(1, 0, 100), 50, 0), 0.5)     # mid-fade
    assert close(transferPullWeightAt(Cfg(1, 0, 100), 100, 0), 0)      # end weight at steps
    assert close(transferPullWeightAt(Cfg(1, 0, 100), 500, 0), 0)      # held past the end
    assert close(transferPullWeightAt(Cfg(1, 0, 100), 10, 50), 1)      # before the anchor
    assert close(transferPullWeightAt(Cfg(0.5, 0, 100), 0, 0), 0.5)
    assert close(transferPullWeightAt(Cfg(0, 0, 100), 999, 0), 0)      # pull disabled
    assert close(transferPullWeightAt(Cfg(1, 0.2, 100), 100, 0), 0.2)  # nonzero end held
    assert close(transferPullWeightAt(Cfg(1, 0.2, 0), 0, 0), 0.2)      # steps==0 -> end for ts >= anchor
    assert close(transferPullWeightAt(Cfg(1, 0.2, 0), 5, 10), 1)       # steps==0 before anchor -> start
    assert close(transferPullWeightAt(Cfg(1, 0.5, 100), 50, 0), 0.75)  # rising schedule allowed
    print("pull weight schedule: OK")


def testTeacherPullGradients():
    torch.manual_seed(0)
    teacher = makePPO(1e-3)
    student = makePPO(3e-3)
    pull = TeacherPull(teacher, None, 0)

    obs = torch.randn(64, obsSize)
    masks = torch.ones(64, numActions, dtype=torch.bool)
    probs = student.policyProbs(obs, masks)  # The live grad tensors learn() would pass
    values = student.values(obs)
    loss = pull.loss(probs, values, obs, masks)
    assert loss.requires_grad, "pull loss must stay connected to the student graph"
    assert loss.item() > 0
    loss.backward()
    gradSum = sum(p.grad.abs().sum().item() for p in student.models["policy"].parameters()
                  if p.grad is not None)
    assert gradSum > 0, "no gradient reached the student policy"
    for model in teacher.models.values():
        for p in model.parameters():
            assert p.grad is None, "gradient leaked into the frozen teacher"
        assert not model.training, "teacher must stay in eval mode"

    # Student == teacher (fp32, exact copy): the KL collapses to ~0
    student2 = makePPO(1e-3)
    with torch.no_grad():
        for name in student2.models:
            student2.models[name].load_state_dict(teacher.models[name].state_dict())
    loss2 = pull.loss(student2.policyProbs(obs, masks), student2.values(obs), obs, masks)
    assert loss2.item() < 1e-6, f"identical nets gave KL {loss2.item()}"

    # Through the obs adapter: cross-team-size pull computes and backprops fine
    teacher1v1 = makePPO(1e-3, obs1v1)
    student2v2 = makePPO(3e-3, obs2v2)
    adapter = makeObsAdapter(obs2v2, 4, obs1v1, context="Pull test")
    pullAdapted = TeacherPull(teacher1v1, adapter, 0)
    obs2 = torch.randn(64, obs2v2)
    loss3 = pullAdapted.loss(student2v2.policyProbs(obs2, masks), student2v2.values(obs2), obs2, masks)
    assert torch.isfinite(loss3) and loss3.requires_grad
    loss3.backward()
    print(f"pull gradients: OK (different nets KL {loss.item():.4f}, identical {loss2.item():.2e})")


def testTeacherPullFp16Masks():
    # The NaN trap the fp32 KL exists to prevent: an fp16 prob clamped at 1e-11
    # (below fp16's smallest subnormal ~6e-8) rounds to 0, and 0 * log(0) is NaN.
    # Simulate the fp16 student side directly by passing half-precision probs
    torch.manual_seed(0)
    teacher = makePPO(1e-3)
    student = makePPO(3e-3)
    pull = TeacherPull(teacher, None, 0)

    obs = torch.randn(64, obsSize)
    masks = torch.ones(64, numActions, dtype=torch.bool)
    masks[:, 1:] = False  # All but one action masked: the exact NaN terrain
    sProbs = student.policyProbs(obs, masks).half()  # Rounds the 1e-11 tail to 0

    loss = pull.loss(sProbs, student.values(obs).half(), obs, masks)
    assert torch.isfinite(loss), "fp16 student probs + heavy masks produced NaN/inf"
    loss.backward()
    for p in student.models["policy"].parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), "NaN/inf grads from the masked pull"
    print("pull fp16 mask finiteness: OK")


def testLearnWithPull():
    torch.manual_seed(0)
    teacher = makePPO(1e-3)
    student = makePPO(3e-3)
    student.cfg.batchSize = 128
    student.cfg.miniBatchSize = 64
    student.cfg.epochs = 1
    pull = TeacherPull(teacher, None, 0)

    expSize = 128
    obs = torch.randn(expSize, obsSize)
    masks = torch.ones(expSize, numActions, dtype=torch.bool)
    exp = {
        "obs": obs, "masks": masks,
        "actions": torch.randint(numActions, (expSize,)),
        "logProbs": torch.randn(expSize) * 0.01,
        "advantages": torch.randn(expSize),
        "targetValues": torch.randn(expSize),
    }
    before = {n: {k: v.clone() for k, v in m.state_dict().items()}
              for n, m in teacher.models.items()}

    report = {}
    student.learn(exp, report, teacherPull=pull, teacherWeight=1)
    assert "Teacher Pull Loss" in report, "learn() didn't report the pull loss"

    for name, model in teacher.models.items():
        for key, val in model.state_dict().items():
            assert torch.equal(val, before[name][key]), f"teacher mutated at {name}.{key}"
        assert not model.training

    # No pull: no teacher forward, key absent, learn still works
    report2 = Report()
    student.learn(exp, report2)
    assert "Teacher Pull Loss" not in report2.data
    print("learn() with/without pull: OK")


def testGammaRamp():
    from types import SimpleNamespace

    def rampCfg(start, end, steps):
        cfg = PPOConfig()
        cfg.gaeGamma = start
        cfg.gammaEnd = end
        cfg.gammaSteps = steps
        return cfg

    def gammaAt(cfg, ts):
        # gaeGammaAt is a PPO method but pure in its inputs; call it unbound so the
        # test needs no model construction
        return PPO.gaeGammaAt(SimpleNamespace(cfg=cfg), ts)

    assert abs(gammaAt(rampCfg(0.993, 0.997, 10**10), 0) - 0.993) < 1e-12      # start
    assert abs(gammaAt(rampCfg(0.993, 0.997, 10**10), 5 * 10**9) - 0.995) < 1e-12  # midpoint
    assert abs(gammaAt(rampCfg(0.993, 0.997, 10**10), 10**10) - 0.997) < 1e-12  # end
    assert abs(gammaAt(rampCfg(0.993, 0.997, 10**10), 10**11) - 0.997) < 1e-12  # held past end
    assert abs(gammaAt(rampCfg(0.993, 0.997, 10**10), 123) - 0.993) < 1e-9      # near start
    assert gammaAt(rampCfg(0.993, 0.997, 0), 10**10) == 0.993                   # steps=0: off
    assert gammaAt(rampCfg(0.993, 0, 10**10), 10**10) == 0.993                  # end=0: off
    assert abs(gammaAt(rampCfg(0.997, 0.99, 100), 100) - 0.99) < 1e-12          # descending works
    print("gamma ramp: OK")


def main():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as folder:
        testLoadTeacherValidation(folder)
        testLoadTeacherRoundTrip(folder)
    testObsAdapter()
    testDistillLearnConverges()
    testCrossSizeDistillConverges()
    testTransferPullWeightAt()
    testTeacherPullGradients()
    testTeacherPullFp16Masks()
    testLearnWithPull()
    testGammaRamp()
    print("\nAll distill tests passed.")


if __name__ == "__main__":
    main()
