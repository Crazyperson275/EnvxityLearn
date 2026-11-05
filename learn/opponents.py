import numpy as np
import torch

from .ppo import makeActorFor, policyProbs, sampleActions


# A frozen policy version duck-typed to what makeActorFor needs (no critic, no optimizer)
class StaticPolicy:
    def __init__(self, models, device, useFP16, temperature):
        self.models = models
        self.device = device
        self.useFP16 = useFP16
        self.temperature = temperature

    @torch.no_grad()
    def act(self, obs, masks):
        return sampleActions(policyProbs(self.models, obs, masks, self.temperature), False)


# Runs the orange side of some games with a random saved policy version instead of the
# live policy, diversifying self-play beyond "beat your own mirror". Opponent-side
# experience is still collected (for the reward pipeline) but never trained on; the
# Learner filters those players out. Re-picks a random version whenever a new one is saved
class PastOpponentManager:
    def __init__(self, learner):
        cfg = learner.cfg
        self.versions = learner.versions
        self.envSet = learner.envSet
        self.rng = learner.rng
        self.actor = None
        self.pickedTs = 0
        self.seenNewest = None

        # The last games, so game 0 (what render mode shows) stays self-play
        numGames = len(self.envSet.arenaPlayerStartIdx)
        numPastGames = min(int(round(cfg.pastOpponentChance * numGames)), numGames - 1)
        pastGames = np.arange(numGames - numPastGames, numGames)
        teams = self.envSet.getStats()["team"]
        self.playerIdx = np.flatnonzero(np.isin(learner.playerGame, pastGames) & (teams == 1))
        print(f"PastOpponents: {numPastGames}/{numGames} games train against saved versions "
              f"({len(self.playerIdx)} opponent players)")

        ppo = learner.ppo
        self.makePolicy = lambda models: StaticPolicy(
            models, ppo.device, ppo.useFP16, ppo.cfg.policyTemperature)
        self.refresh()

    def refresh(self, report=None):
        versions = self.versions.versions if self.versions else []
        if self.actor is not None and report is not None:
            report["Opponent Version"] = self.pickedTs
        if not versions:
            return  # Fresh run: the first version appears after iteration 1
        newest = versions[-1]["timesteps"]
        if self.actor is not None and newest == self.seenNewest:
            return
        version = versions[int(self.rng.integers(len(versions)))]
        self.actor = makeActorFor(
            self.makePolicy(version["models"]), len(self.playerIdx),
            self.envSet.obsSize, self.envSet.numActions)
        self.pickedTs = version["timesteps"]
        self.seenNewest = newest
        if report is not None:
            report["Opponent Version"] = self.pickedTs
        print(f"PastOpponents: now playing version {self.pickedTs:,}")
