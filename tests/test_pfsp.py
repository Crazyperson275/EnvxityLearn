# Unit tests for PFSP (prioritized fictitious self-play) opponent sampling.
# Runs offline - the shared fakes and the stubbed makeActorFor live in fakes.py.
# Usage: python tests/test_pfsp.py
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from learn.opponents import PFSPConfig
from learn.versions import PolicyVersions, SkillTrackerConfig

from fakes import FakeEnvSet, actorBuilds, makeManager, patchActor, version

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print(f"FAIL: {name}")


patchActor()

# --- Multi-opponent deployment -----------------------------------------------

mgr, _ = makeManager(numVersions=5, pastChance=0.5, numOpponents=3, enabled=True)
check("deploys numOpponents distinct versions",
      len(mgr.groups) == 3 and len({g.id for g in mgr.groups}) == 3)
players = np.concatenate([g.playerIdx for g in mgr.groups])
games = np.concatenate([g.gameIdx for g in mgr.groups])
check("groups partition the past games once each", np.array_equal(np.sort(games), mgr.gameIdx))
check("groups partition the opponent players", np.array_equal(np.sort(players), np.sort(mgr.playerIdx)))

mgr2, _ = makeManager(numVersions=2, numOpponents=4, enabled=True)
check("numOpponents capped by pool size", len(mgr2.groups) == 2)

# Zero past games (render mode: numGames=1 -> gameIdx empty) must not crash
mgr3, _ = makeManager(numVersions=3, pastChance=0.0, numOpponents=4, enabled=True)
check("no past games + PFSP deploys nothing", mgr3.groups == [])
mgr4, _ = makeManager(numVersions=3, pastChance=0.0, enabled=False)
check("no past games + uniform survives", isinstance(mgr4.groups, list))

# chance > 0 but it rounds to 0 games (a single game like render mode): versions
# ARE picked, so deploy() must skip the empty chunks instead of building 0-player
# actors for them
patchActor()
mgr5, _ = makeManager(numVersions=3, pastChance=0.2, numOpponents=4, enabled=True,
                     envSet=FakeEnvSet(1))
check("rounds-to-0-games + PFSP deploys nothing, builds no actors",
      mgr5.groups == [] and len(actorBuilds) == 0)
mgr6, _ = makeManager(numVersions=3, pastChance=0.2, enabled=False, envSet=FakeEnvSet(1))
check("rounds-to-0-games + uniform deploys nothing, builds no actors",
      mgr6.groups == [] and len(actorBuilds) == 0)

# Empty pool (fresh run before the first version is saved)
mgr7, _ = makeManager(versions=[], pastChance=0.5, numOpponents=2, enabled=True)
check("empty pool deploys nothing", mgr7.groups == [] and len(actorBuilds) == 0)

# --- priorities() ------------------------------------------------------------

mgr, _ = makeManager()
mgr.pfsp = PFSPConfig(explore=0.25, hardWinRate=0.5, easyWinRate=0.85)
vs = mgr.versions.versions
vs[0]["winRate"], vs[1]["winRate"], vs[2]["winRate"] = None, 0.675, 0.9  # max, half, zero
p = mgr.priorities(vs)
check("priorities sum to 1", abs(p.sum() - 1) < 1e-9)
e = 0.25  # weights (1, 0.5, 0) -> (1-e)*w/1.5 + e/3
check("unmeasured gets max priority", abs(p[0] - (0.75 / 1.5 + e / 3)) < 1e-9)
check("half-fade priority", abs(p[1] - (0.375 / 1.5 + e / 3)) < 1e-9)
check("dominated only gets explore", abs(p[2] - e / 3) < 1e-9)

for v in vs:
    v["winRate"] = 0.99  # everything dominated -> uniform via the explore floor
check("all-dominated falls back to uniform", np.allclose(mgr.priorities(vs), 1 / 3))

# --- recordOutcomes() --------------------------------------------------------

mgr, envSet = makeManager(pastChance=0.1, numOpponents=1, ema=0.5)  # one past game
vs = mgr.versions.versions
mgr.groups[0].id = vs[0]["id"]  # tests below assert on vs[0]

envSet.ballY[:] = 5000  # ball in orange's goal: the past version conceded, agent won
envSet.terminals[:] = 1
mgr.recordOutcomes(envSet, {})
check("first win starts EMA at 1.0", vs[0]["winRate"] == 1.0 and vs[0]["games"] == 1)

envSet.ballY[:] = -5000  # agent conceded
mgr.recordOutcomes(envSet, {})
check("EMA update on loss", vs[0]["winRate"] == 0.5 and vs[0]["games"] == 2)

envSet.terminals[:] = 2  # truncations have no winner
envSet.ballY[:] = 5000
mgr.recordOutcomes(envSet, {})
check("truncations ignored", vs[0]["winRate"] == 0.5 and vs[0]["games"] == 2)

report = {}
envSet.terminals[:] = 1
mgr.recordOutcomes(envSet, report)
check("EMA math 0.5 -> 0.75 on win", vs[0]["winRate"] == 0.75)
check("report gets win rate", report["Opponent Win Rate"] == 0.75)

mgr.groups[0].id = "evicted"  # deployed version left the pool
mgr.recordOutcomes(envSet, {})  # must not crash or corrupt anything
check("evicted deployment is a no-op", vs[0]["winRate"] == 0.75)

# Outcome routing: two groups, opposite results reach two different versions
mgr, envSet = makeManager(numVersions=3, pastChance=0.2, numOpponents=2, ema=1.0, enabled=True)
byId = {v["id"]: v for v in mgr.versions.versions}
envSet.terminals[:] = 1
envSet.ballY[mgr.groups[0].gameIdx] = 5000  # group 0's version lost
envSet.ballY[mgr.groups[1].gameIdx] = -5000  # group 1's version won
mgr.recordOutcomes(envSet, {})
check("outcome routing: group 0's version lost", byId[mgr.groups[0].id]["winRate"] == 1.0)
check("outcome routing: group 1's version won", byId[mgr.groups[1].id]["winRate"] == 0.0)

# --- refresh(): PFSP cadence -------------------------------------------------

patchActor()
mgr, _ = makeManager(numVersions=1, numOpponents=1, enabled=True, reselectEvery=3)
# __init__ picked the only version: 1 build, iterationsSincePick = 0
mgr.refresh()  # 0 < 3: counts only
mgr.refresh()  # 1 < 3: counts only
check("same-version re-picks don't rebuild the actor",
      len(actorBuilds) == 1 and mgr.iterationsSincePick == 2)
mgr.refresh()  # 2 < 3: counts only -> it = 3
mgr.refresh()  # 3 >= 3: re-picks (same single version, so still no rebuild)
check("re-pick after reselectEvery", mgr.iterationsSincePick == 0 and len(actorBuilds) == 1)

mgr.versions.versions.append(version(2000))
mgr.versions.versions.append(version(3000))
mgr.refresh()  # new version appeared: immediate re-pick despite it = 0 < 3
check("new version forces immediate re-pick",
      mgr.iterationsSincePick == 0 and mgr.seenNewest == 3000 and len(mgr.groups) == 1)

# Re-deploying the same version keeps the old actor (no CUDA graph re-capture)
buildsBefore = len(actorBuilds)
mgr.iterationsSincePick = 3
mgr.versions.versions = [mgr.versions.versions[0]]  # pool shrinks to the deployed one
mgr.refresh()
check("unchanged pick reuses the actor", len(actorBuilds) == buildsBefore)

# --- refresh(): staleness drift ----------------------------------------------

mgr, _ = makeManager(enabled=True, numOpponents=1, reselectEvery=3, stalenessRate=0.1)
vs = mgr.versions.versions
deployed = next(v for v in vs if v["id"] == mgr.groups[0].id)
others = [v for v in vs if v["id"] != mgr.groups[0].id]
deployed["winRate"], others[0]["winRate"], others[1]["winRate"] = 0.6, 0.4, None
mgr.iterationsSincePick = 3  # force the reselect branch
mgr.refresh()
check("staleness drifts unplayed versions up", abs(others[0]["winRate"] - 0.46) < 1e-9)
check("deployed version not drifted", deployed["winRate"] == 0.6)
check("unmeasured stays unmeasured", others[1]["winRate"] is None)

# --- refresh(): uniform mode regression --------------------------------------

patchActor()
mgr, _ = makeManager(enabled=False)
check("uniform mode deploys a single version", len(mgr.groups) == 1)
base = len(actorBuilds)  # __init__ picked once
mgr.refresh(), mgr.refresh()
check("uniform mode keeps same version (no rebuild)",
      len(actorBuilds) == base and mgr.seenNewest == 3000)
mgr.versions.versions.append(version(9999))
mgr.refresh()
check("uniform mode re-picks on new version", len(actorBuilds) == base + 1)

# --- PolicyVersions persistence round-trip -----------------------------------

tmp = tempfile.mkdtemp()
try:
    class PVTestPPO:
        device = torch.device("cpu")

        def copyPolicy(self):
            return {}

    pvCfg = SimpleNamespace(skillTracker=SkillTrackerConfig(), checkpointFolder=tmp,
                            maxOldVersions=8, tsPerVersion=100)
    pvLearner = SimpleNamespace(cfg=pvCfg, ppo=PVTestPPO(), rng=np.random.default_rng(0))
    pv = PolicyVersions(pvLearner, None)
    pv.add(100)
    pv.versions[-1]["winRate"] = 0.75
    pv.versions[-1]["games"] = 12
    pv.save()

    reloaded = PolicyVersions(pvLearner, None)
    reloaded.load(150)
    check("win rate survives save/load", reloaded.versions[0]["winRate"] == 0.75)
    check("games survive save/load", reloaded.versions[0]["games"] == 12)

    statsPath = os.path.join(tmp, "policy_versions", "100", "stats.json")
    with open(statsPath) as f:  # strip PFSP keys to emulate a pre-PFSP save
        state = json.load(f)
    del state["winRate"], state["games"]
    with open(statsPath, "w") as f:
        json.dump(state, f)
    legacy = PolicyVersions(pvLearner, None)
    legacy.load(150)
    check("old stats.json loads as unmeasured",
          legacy.versions[0]["winRate"] is None and legacy.versions[0]["games"] == 0)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
