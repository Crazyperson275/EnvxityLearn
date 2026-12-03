# PFSP bookkeeping (learn/opponents.py) on stub versions. Run with the Python313 exe:
#
#   python bench/pfsp_check.py
import os
import sys
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learn.opponents import PastOpponentManager, PFSPConfig  # noqa: E402


def manager(versions, numGames=8, **pfsp):
    m = PastOpponentManager.__new__(PastOpponentManager)  # No Learner or actors needed
    m.pfsp, m.rng = PFSPConfig(enabled=True, **pfsp), np.random.default_rng(0)
    m.versions = NS(versions=versions)
    m.gameIdx = np.arange(numGames)
    m.groups, m.seenNewest, m.iterationsSincePick = [], None, 0
    m.picks = []
    m.deploy = lambda picked, chunks: (m.picks.append([v["id"] for v in picked]),
                                       setattr(m, "groups", [NS(id=v["id"], gameIdx=c)
                                                             for v, c in zip(picked, chunks)]))
    m.reportDeployed = lambda *args, **kwargs: None
    return m


def version(i, winRate, **extra):
    return dict(id=i, winRate=winRate, games=500, timesteps=i, **extra)


def exploiter(winRate):
    return dict(id="X", winRate=winRate, games=100, external=True, exploiter=True, name="X")


# Exploiters without a slice join the regular draw
for floor, share, rate in ((0, 0.03, 0.3), (0, 0, 0.3), (0.4, 0, 0.99)):
    m = manager([version(1, 0.6), exploiter(rate)], exploiterFloor=floor, exploiterCheckShare=share,
                reselectEvery=1)
    m.refresh()
    assert "X" in m.picks[0], (floor, share, rate, m.picks)

# reselectEvery = 4 re-picks every 4th iteration
m = manager([version(i, 0.6) for i in range(8)], reselectEvery=4)
at = []
for it in range(13):
    before = len(m.picks)
    m.refresh()
    if len(m.picks) > before:
        at.append(it)
assert at == [0, 4, 8, 12], at

# Staleness lowers the priority of the pick, never the measured win rate
pool = [version(i, 0.6) for i in range(8)]
m = manager(pool, reselectEvery=1)
for _ in range(50):
    m.refresh()
assert all(v["winRate"] == 0.6 for v in pool) and any(v.get("staleness", 0) > 0 for v in pool)
p = m.priorities([version(1, 0.6), version(2, 0.6, staleness=0.9)])
assert p[0] > p[1]

# explore = 0 with beaten versions still draws
m = manager([version(1, 1.0), version(2, 1.0), version(3, 0.2),
             dict(id="e", winRate=1.0, games=1, external=True, name="e")], explore=0, externalFloor=0.2)
assert len(m.sample(m.versions.versions)) == 4
assert len(m.sampleExploiters([exploiter(1.0), exploiter(1.0)], 4)) == 2

# The episode running while the opponent changed doesn't count; the next one does.
# A game that had just ended resets first, so it counts at once
old, new = version(1, 0.5), dict(id=2, winRate=None, games=0)
m = PastOpponentManager.__new__(PastOpponentManager)
m.pfsp, m.versions, m.groups = PFSPConfig(), NS(versions=[old, new]), []
m.reportDeployed = lambda *args, **kwargs: None
env = NS(terminals=np.array([0, 2]), obsSize=1, numActions=1, getBallPos=lambda: np.array([[0, 5000, 0]] * 2))
m.envSet, m.gameOwner, m.skipGame = env, {}, np.zeros(2, bool)
m.playerIdx, m.gamePlayers = np.arange(2), np.arange(2)
m.ppo = NS(device=NS(type="cpu"))
m.staticPolicy, m.galactus, m.inferUnits, m.externalActors = lambda v: None, None, [], {}
import learn.opponents  # noqa: E402
learn.opponents.makeActorFor = lambda *args: NS()
m.deploy([new], [np.arange(2)])
assert m.skipGame.tolist() == [True, False]
env.terminals = np.array([1, 1])
m.recordOutcomes(env, None)
assert new["games"] == 1 and new["winRate"] == 1.0
m.recordOutcomes(env, None)
assert new["games"] == 3
m.deploy([new], [np.arange(2)])  # Same opponent again: nothing to skip
assert not m.skipGame.any()

print("ALL PASSED")
