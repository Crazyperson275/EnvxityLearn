# Shared fakes for the offline opponent-pool tests (test_pfsp.py,
# test_external_opponents.py): fake EnvSet/PPO/learner pieces and a stubbed
# makeActorFor, so the PFSP/opponent logic runs without a GPU. Needs the sim
# package importable (versions.py does "import sim"), but never steps an env
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import learn.opponents as opponents
from learn.opponents import PFSPConfig, PastOpponentManager


class FakeEnvSet:
    def __init__(self, numGames, playersPerGame=2, obsSize=10, numActions=4):
        self.arenaPlayerStartIdx = list(range(0, numGames * playersPerGame, playersPerGame))
        self.numPlayers = numGames * playersPerGame
        self.playersPerGame = playersPerGame
        self.obsSize, self.numActions = obsSize, numActions
        self.obsQuerySize = self.obsTokenSize = 0
        self.obsVersion, self.actionTableHash = "fakeobs:1", 1234
        self.terminals = np.zeros(numGames, np.int8)
        self.ballY = np.zeros(numGames)

    def getStats(self):
        n = len(self.arenaPlayerStartIdx)
        # Blue half then orange half within each game, like the real EnvSet
        return {"team": np.tile(np.repeat([0, 1], self.playersPerGame // 2), n),
                "ballPos": np.column_stack([np.zeros(n), self.ballY, np.zeros(n)])}


class FakePPO:
    device = torch.device("cpu")
    useFP16 = False
    cfg = SimpleNamespace(policyTemperature=1.0)


# A regular pool version, or an external one when external=True (then ts is the name)
def version(ts, **extra):
    v = {"id": f"v{ts}", "models": {}, "ratings": {}, "winRate": None, "games": 0}
    if extra.pop("external", False):
        v.update({"external": True, "name": str(ts)})
    else:
        v["timesteps"] = ts
    v.update(extra)
    return v


def makeManager(numVersions=3, pastChance=0.2, versions=None, envSet=None, **pfspKwargs):
    cfg = SimpleNamespace(randomSeed=0, pastOpponentChance=pastChance, pfsp=PFSPConfig(**pfspKwargs))
    envSet = envSet or FakeEnvSet(10)
    numGames = len(envSet.arenaPlayerStartIdx)
    learner = SimpleNamespace(
        cfg=cfg, envSet=envSet, ppo=FakePPO(), playerGame=np.repeat(np.arange(numGames), envSet.playersPerGame),
        versions=SimpleNamespace(versions=versions if versions is not None
                                 else [version((i + 1) * 1000) for i in range(numVersions)]))
    return PastOpponentManager(learner), envSet


# How many actors the stubbed makeActorFor has built; cleared by patchActor().
# Mutated in place so importers keep seeing updates
actorBuilds = []


def patchActor():
    actorBuilds.clear()
    opponents.makeActorFor = lambda policy, n, obs, act: actorBuilds.append(1) or object()
