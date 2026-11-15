# Unit tests for external opponents: loadPPO rebuild + validation, PolicyVersions
# .loadExternal (identity, adapters, stats persistence), the externalFloor sampling
# floor, the external actor cache, and obs-projection orientation. Offline, the
# shared fakes live in fakes.py.
# Usage: python tests/test_external_opponents.py
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import learn.opponents as opponents
from learn.distill import ADV_HEADER_SIZE, ADV_PLAYER_BLOCK, loadTeacher, makeObsAdapter
from learn.opponents import PFSPConfig
from learn.ppo import PPO, PPOConfig, loadPPO
from learn.versions import PolicyVersions, SkillTrackerConfig

from fakes import FakeEnvSet, makeManager, version

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print(f"FAIL: {name}")


def expectError(fn, typ, what):
    try:
        fn()
    except typ as e:
        assert what in str(e), f"error message lacks '{what}':\n{e}"
        return
    raise AssertionError(f"expected {typ.__name__} containing '{what}'")


numActions = 8
obs1v1 = ADV_HEADER_SIZE + 2 * ADV_PLAYER_BLOCK  # 109
obs2v2 = ADV_HEADER_SIZE + 4 * ADV_PLAYER_BLOCK  # 167


def makePPO(obs=16, actions=numActions, temperature=1):
    cfg = PPOConfig()
    cfg.policy.layerSizes = [16, 16]
    cfg.critic.layerSizes = [16, 16]
    cfg.sharedHead.layerSizes = [16]
    cfg.useFP16 = False
    ppo = PPO(obs, actions, cfg, torch.device("cpu"))
    ppo.cfg.policyTemperature = temperature
    return ppo


def savePPO(folder, name, obs=16, actions=numActions, envVersions=None, temperature=1):
    folder = os.path.join(folder, name)
    os.makedirs(folder, exist_ok=True)
    state = makePPO(obs, actions, temperature).state()
    if envVersions is not None:
        state["envVersions"] = envVersions
    torch.save(state, os.path.join(folder, "models.pt"))
    return folder


def makePV(folder, envSet, maxOldVersions=8):
    cfg = SimpleNamespace(skillTracker=SkillTrackerConfig(), checkpointFolder=folder,
                          maxOldVersions=maxOldVersions, tsPerVersion=100)
    learner = SimpleNamespace(cfg=cfg, ppo=SimpleNamespace(device=torch.device("cpu"),
                                                           copyPolicy=lambda: {}),
                              rng=np.random.default_rng(0), envSet=envSet)
    return PolicyVersions(learner, None)


tmp = tempfile.mkdtemp()
try:
    # --- loadPPO: rebuild + validation ----------------------------------------

    ppo = makePPO()
    folder = os.path.join(tmp, "plain")
    os.makedirs(folder, exist_ok=True)
    torch.save(ppo.state(), os.path.join(folder, "models.pt"))
    loaded = loadPPO(folder, torch.device("cpu"), numActions)
    obs = torch.randn(64, 16)
    masks = torch.ones(64, numActions, dtype=torch.bool)
    check("loadPPO round trip (folder path)",
          torch.allclose(ppo.policyProbs(obs, masks), loaded.policyProbs(obs, masks), atol=1e-6))
    check("loadPPO restores the saved temperature", loaded.cfg.policyTemperature == 1)

    folder = savePPO(tmp, "hot", temperature=0.5)
    check("loadPPO restores a non-default temperature",
          loadPPO(folder, torch.device("cpu"), numActions).cfg.policyTemperature == 0.5)

    expectError(lambda: loadPPO(folder, torch.device("cpu"), numActions + 1),
                RuntimeError, "different action space")

    envA, envB = {"obs": "fakeobs:1", "actionTable": 111}, {"obs": "fakeobs:1", "actionTable": 222}
    folder = savePPO(tmp, "envcheck", envVersions=envA)
    check("loadPPO accepts a matching envVersions",
          loadPPO(folder, torch.device("cpu"), numActions, envVersions=envA) is not None)
    expectError(lambda: loadPPO(folder, torch.device("cpu"), numActions, envVersions=envB),
                RuntimeError, "different environment")

    folder = savePPO(tmp, "legacy")  # no envVersions in the save
    captured = io.StringIO()
    with redirect_stdout(captured):
        loaded = loadPPO(folder, torch.device("cpu"), numActions, envVersions=envA)
    check("legacy save warns and still loads",
          loaded is not None and "predates env versioning" in captured.getvalue())

    # loadTeacher passes envVersions through (its mismatch path is only ever hit
    # in unit tests - the real 1v1 transfer model is a legacy save)
    folder = savePPO(tmp, "envcheck2", envVersions=envA)
    expectError(lambda: loadTeacher(os.path.join(folder, "models.pt"), numActions,
                                    torch.device("cpu"), envVersions=envB),
                RuntimeError, "different environment")

    # --- loadExternal: identity, adapters, stats -------------------------------

    env = FakeEnvSet(4, playersPerGame=2, obsSize=16, numActions=numActions)
    pv = makePV(tmp, env)
    ckpt = savePPO(tmp, "2500000", obs=16)
    pv.loadExternal([ckpt])
    ext = pv.versions[0]
    check("equal-size external loads", len(pv.versions) == 1 and ext["external"] is True)
    check("external carries no timesteps", "timesteps" not in ext)
    check("external has no adapter", ext["adapter"] is None)
    check("digit folder name is formatted", ext["name"] == "2.5M")
    check("critic stripped from external models", "critic" not in ext["models"])

    # Same bytes under a different path: same identity, skipped
    dup = os.path.join(tmp, "duplicate")
    os.makedirs(dup, exist_ok=True)
    shutil.copyfile(os.path.join(ckpt, "models.pt"), os.path.join(dup, "models.pt"))
    pv.loadExternal([ckpt, dup])
    check("duplicate content is skipped", len(pv.versions) == 1)

    env2v2 = FakeEnvSet(4, playersPerGame=4, obsSize=obs2v2, numActions=numActions)
    pv = makePV(tmp, env2v2)
    pv.loadExternal([savePPO(tmp, "1v1", obs=obs1v1)])
    ext = pv.versions[0]
    check("1v1 external gets the obs projection",
          ext["adapter"] is not None and ext["obsSize"] == obs1v1)
    check("projection outputs the teacher's width",
          ext["adapter"].projectNumpy(np.zeros((3, obs2v2))).shape == (3, obs1v1))

    pv = makePV(tmp, env2v2)
    env1v1 = FakeEnvSet(4, playersPerGame=2, obsSize=obs1v1, numActions=numActions)
    pv = makePV(tmp, env1v1)
    expectError(lambda: pv.loadExternal([savePPO(tmp, "bigger", obs=obs2v2)]),
                RuntimeError, "larger-obs model")
    expectError(lambda: pv.loadExternal([savePPO(tmp, "odd", obs=100)]),
                RuntimeError, "Can't project")

    # PFSP stats persist through save() and re-attach on the next loadExternal
    pv = makePV(tmp, env1v1)
    pv.loadExternal([savePPO(tmp, "persist", obs=obs1v1)])
    pv.versions[0]["winRate"], pv.versions[0]["games"] = 0.625, 42
    pv.save()
    versionsFolder = os.path.join(tmp, "policy_versions")
    check("save() writes no version folder for externals",
          os.listdir(versionsFolder) == ["external_stats.json"])
    with open(os.path.join(versionsFolder, "external_stats.json")) as f:
        stats = json.load(f)
    check("external stats keyed by content hash",
          list(stats.values())[0] == {"winRate": 0.625, "games": 42})
    reloaded = makePV(tmp, env1v1)
    reloaded.loadExternal([os.path.join(tmp, "persist")])
    check("external stats re-attach on reload",
          reloaded.versions[0]["winRate"] == 0.625 and reloaded.versions[0]["games"] == 42)
    empty = makePV(tmp, env1v1)
    empty.load(150)  # only external_stats.json exists: no digit folders to load
    check("load() ignores external_stats.json", empty.versions == [])

    # --- add() pruning never cuts externals ------------------------------------

    pv = makePV(tmp, env, maxOldVersions=2)
    pv.loadExternal([ckpt])
    for ts in (100, 200, 300):
        pv.add(ts)
    externals = [v for v in pv.versions if v.get("external")]
    regular = [v for v in pv.versions if not v.get("external")]
    check("pruning keeps externals", len(externals) == 1)
    check("pruning caps only the regular versions",
          [v["timesteps"] for v in regular] == [200, 300])

    # --- deploy: adapter wiring + actor cache -----------------------------------

    class RecordingActor:
        def __init__(self):
            self.widths = []

        def __call__(self, obs, masks):
            self.widths.append(obs.shape[1])
            return np.zeros(len(obs), np.int32), None

    built = []
    opponents.makeActorFor = (lambda policy, n, o, a:
                              built.append(RecordingActor()) or built[-1])

    class SliceAdapter:
        def __init__(self, width):
            self.width = width

        def projectNumpy(self, obs):
            return obs[:, :self.width]

    extA = version("A", external=True, obsSize=6, adapter=SliceAdapter(6))
    extB = version("B", external=True, obsSize=8, adapter=SliceAdapter(8))
    mgr, _ = makeManager(versions=[extA, extB], pastChance=0.5, numOpponents=2, enabled=True)
    mgr.deploy([extA, extB])  # deterministic order, independent of the init sample
    fullObs = np.zeros((5, 10))
    fullMasks = np.ones((5, numActions), bool)
    byId = {g.id: g for g in mgr.groups}
    # The late-binding hazard: each wrapper must use its OWN adapter, not the last
    # loop iteration's - so A's call must record width 6 (never 8)
    byId["vA"].actor(fullObs, fullMasks)
    widths = [w for actor in built for w in actor.widths]
    check("external A projects with its own adapter", widths == [6])
    byId["vB"].actor(fullObs, fullMasks)
    widths = [w for actor in built for w in actor.widths]
    check("external B projects with its own adapter", widths == [6, 8])

    # Cache: same shape reuses, a shape change rebuilds, the old shape survives a
    # gap (LRU cap 2 per external). 5 past games with one orange player each:
    # k=1 -> one 5-player chunk, k=2 -> 2/3-player chunks. Cleared first so the
    # init sample's (random) chunk assignment can't shift the keys under us
    mgr.externalActors.clear()
    built.clear()
    mgr.deploy([extA, extB])  # 2 builds
    mgr.deploy([extA, extB])
    check("same picks reuse the cached actors", len(built) == 2)
    mgr.deploy([extA])  # A's chunk grows to all 5 players: new shape, new build
    check("chunk-shape change rebuilds", len(built) == 3)
    mgr.deploy([extA, extB])  # back to the 2/3-player shapes: both still cached
    check("previous shape survives in the cache", len(built) == 3)
    aKeys = [k for k in mgr.externalActors if k[0] == "vA"]
    check("cache is keyed per captured shape",
          len(aKeys) == 2 and {k[1] for k in aKeys} == {3, 5})

    # --- empty regular pool ------------------------------------------------------

    ext = version("ext", external=True, obsSize=10)
    mgr, _ = makeManager(versions=[ext], pastChance=0.2, enabled=True, numOpponents=2)
    check("externals-only pool deploys from step 0",
          len(mgr.groups) == 1 and mgr.groups[0].id == "vext")
    check("newest is None with no regular versions", mgr.seenNewest is None)
    mgr.versions.versions += [version(1000), version(2000)]
    mgr.refresh()
    check("first regular version forces a re-pick", mgr.seenNewest == 2000)

    # runSkillMatches skips instead of rating an external (fake envSet must stay untouched)
    pv = makePV(tmp, env)
    pv.loadExternal([ckpt])
    pv.envSet = object()
    pv.continuation = None
    pv.runSkillMatches({})
    check("runSkillMatches skips with externals only", True)  # reached = returned cleanly

    # Externals update through the same recordOutcomes path as regular versions,
    # and get per-external wandb series (win rate + games) whether deployed or not
    mgr, envSet = makeManager(versions=[version("ext", external=True), version("idle", external=True)],
                              pastChance=0.1, numOpponents=1, enabled=True)
    mgr.deploy(mgr.versions.versions[:1])  # deterministic: only "ext" deployed
    envSet.ballY[:] = 5000
    envSet.terminals[:] = 1
    report = {}
    mgr.recordOutcomes(envSet, report)
    ext = mgr.versions.versions[0]
    check("externals record outcomes like regular versions",
          ext["winRate"] == 1.0 and ext["games"] == 1)
    check("externals are labeled by name in reports", report["Opponent Versions"] == "ext")
    check("deployed external logs its wandb series",
          report.get("External/ext Win Rate") == 1.0 and report.get("External/ext Games") == 1)
    check("undeployed external logs games but no win rate yet",
          report.get("External/idle Games") == 0 and "External/idle Win Rate" not in report)

    # --- priorities(): the external floor ---------------------------------------

    mgr, _ = makeManager(enabled=True)
    mgr.pfsp.explore = 0.1
    versions = [version(1000 + i) for i in range(9)] + [version("ext", external=True)]

    def legacyPriorities(vs):
        # The pre-floor formula, verbatim
        w = np.array([1 if v["winRate"] is None else
                      np.clip((0.85 - v["winRate"]) / (0.85 - 0.5), 0, 1) for v in vs])
        p = np.full(len(vs), 0.1 / len(vs))
        if w.sum() > 0:
            p += 0.9 * w / w.sum()
        return p / p.sum()

    for v in versions:
        v["winRate"] = 0.99  # everything dominated: legacy = uniform explore share
    mgr.pfsp.externalFloor = 0
    check("floor=0 is bit-identical to the legacy priorities",
          np.array_equal(mgr.priorities(versions), legacyPriorities(versions)))
    check("no externals + floor is a no-op",
          np.array_equal(mgr.priorities(versions[:-1]), legacyPriorities(versions[:-1])))

    mgr.pfsp.externalFloor = 0.3
    p = mgr.priorities(versions)
    check("binding floor gives each external exactly floor/n", p[-1] == 0.3)
    check("floored distribution still sums to 1", abs(p.sum() - 1) < 1e-12)
    check("regulars keep their relative weights under the floor", np.allclose(p[:-1], p[:-1].mean()))

    ext["winRate"] = None  # unmeasured external: legacy already gives it 0.91
    mgr.pfsp.externalFloor = 0.1
    check("floor below the natural share doesn't bind",
          np.array_equal(mgr.priorities(versions), legacyPriorities(versions)))

    expectError(lambda: makeManager(externalFloor=1.5), ValueError, "externalFloor")

    # Selection: the per-draw floor shows up in the actual picks (seeded, so the
    # count is deterministic for this rng)
    mgr, _ = makeManager(numVersions=9, enabled=True, numOpponents=1)
    mgr.pfsp.externalFloor = 0.3
    ext = version("ext", external=True)
    for v in mgr.versions.versions + [ext]:
        v["winRate"] = 0.99
    mgr.versions.versions.append(ext)
    picks = sum(any(v["id"] == "vext" for v in mgr.sample(mgr.versions.versions))
                for _ in range(4000))
    check("seeded pick frequency lands on the floor", abs(picks / 4000 - 0.3) < 0.03)

    # With k >= pool size everything deploys, externals included
    mgr2, _ = makeManager(numVersions=1, enabled=True, numOpponents=4)
    mgr2.versions.versions.append(version("ext", external=True))
    picked = mgr2.sample(mgr2.versions.versions)
    check("k capped by pool returns the whole pool, externals included",
          len(picked) == 2 and any(v["id"] == "vext" for v in picked))

    # --- adapter orientation ------------------------------------------------------

    adapter = makeObsAdapter(obs2v2, 4, obs1v1)
    obs = np.random.default_rng(0).normal(0, 100, (7, obs2v2))
    check("projection is orientation-agnostic",
          np.allclose(adapter.projectNumpy(obs), -adapter.projectNumpy(-obs)))
    check("torch projection matches numpy",
          torch.allclose(adapter.projectTorch(torch.from_numpy(obs)),
                         torch.from_numpy(adapter.projectNumpy(obs))))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
