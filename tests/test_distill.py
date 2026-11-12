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

from learn.distill import ADV_HEADER_SIZE, ADV_PLAYER_BLOCK, distillLearn, loadTeacher, makeObsAdapter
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


def main():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as folder:
        testLoadTeacherValidation(folder)
        testLoadTeacherRoundTrip(folder)
    testObsAdapter()
    testDistillLearnConverges()
    testCrossSizeDistillConverges()
    print("\nAll distill tests passed.")


if __name__ == "__main__":
    main()
