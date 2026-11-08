from dataclasses import dataclass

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


@dataclass
class PFSPConfig:
    # Prioritized fictitious self-play for the past opponents: sample versions
    # weighted by a priority from the agent's measured win rate against them
    # (tracked from the past-opponent games themselves) instead of uniformly
    enabled: bool = False

    # Distinct versions played against at once, each driving an equal share of the
    # past-opponent games (capped by the version pool and game count). Sampled
    # without replacement, so they're always different versions
    numOpponents: int = 4

    ema: float = 0.05  # Win-rate EMA step per finished past-opponent game
    explore: float = 0.1  # Fraction of picks kept uniform, refreshing stale estimates

    # Priority as a function of the agent's win rate p against a version: max at
    # p <= hardWinRate, fading linearly to 0 at easyWinRate (dominated versions leave
    # the rotation); unmeasured versions count as hard
    hardWinRate: float = 0.5
    easyWinRate: float = 0.85

    reselectEvery: int = 4  # Iterations between re-picks (each switch re-captures CUDA graphs)
    stalenessRate: float = 0.02  # Per reselect, unplayed versions' win rate drifts up toward 1


# One deployed past version and the games/players it drives
@dataclass(eq=False)
class OpponentGroup:
    ts: int
    gameIdx: np.ndarray
    playerIdx: np.ndarray
    actor: object


# Runs the orange side of some games with saved policy versions instead of the
# live policy, diversifying self-play beyond "beat your own mirror". Opponent-side
# experience is still collected (for the reward pipeline) but never trained on; the
# Learner filters those players out.
#
# Version selection is either uniform (a single version, re-picked whenever a new
# one is saved) or PFSP, which deploys numOpponents distinct versions at once -
# the past-opponent games are split evenly between them - sampled weighted by
# priority from the agent's tracked win rate: competitive versions dominate the
# rotation while dominated ones fade out
class PastOpponentManager:
    def __init__(self, learner):
        cfg = learner.cfg
        self.versions = learner.versions
        self.envSet = learner.envSet
        self.pfsp = cfg.pfsp
        # Own rng: refresh() runs on the collector thread (overlap mode) while the
        # learner thread uses the learner's rng, and np.random Generators aren't
        # safe to share across threads
        self.rng = np.random.default_rng(max(cfg.randomSeed, 0) + 1)
        self.groups = []
        self.seenNewest = None
        self.iterationsSincePick = 0
        # Set by the learner thread after a new version is saved; the collector
        # thread rebuilds its actors between passes (CUDA graph capture lives there)
        self.refreshDue = False

        # The last games, so game 0 (what render mode shows) stays self-play
        numGames = len(self.envSet.arenaPlayerStartIdx)
        numPastGames = min(int(round(cfg.pastOpponentChance * numGames)), numGames - 1)
        self.gameIdx = np.arange(numGames - numPastGames, numGames)
        teams = self.envSet.getStats()["team"]
        self.playerIdx = np.flatnonzero(np.isin(learner.playerGame, self.gameIdx) & (teams == 1))
        self.gamePlayers = learner.playerGame[self.playerIdx]
        print(f"PastOpponents: {numPastGames}/{numGames} games train against saved versions "
              f"({len(self.playerIdx)} opponent players)")

        ppo = learner.ppo
        self.makePolicy = lambda models: StaticPolicy(
            models, ppo.device, ppo.useFP16, ppo.cfg.policyTemperature)
        self.refresh()

    def refresh(self, report=None):
        versions = self.versions.versions if self.versions else []
        if self.groups and report is not None:
            self.reportDeployed(report)
        if not versions:
            return  # Fresh run: the first version appears after iteration 1
        newest = versions[-1]["timesteps"]

        if not self.pfsp.enabled:
            # Uniform: keep the same single version until a new one is saved
            if self.groups and newest == self.seenNewest:
                return
            picked = [versions[int(self.rng.integers(len(versions)))]]
        else:
            # PFSP: re-pick every reselectEvery iterations, or right away when a new
            # version appears or a deployed one falls out of the pool
            pool = {v["timesteps"] for v in versions}
            deployed = {g.ts for g in self.groups}
            if (self.groups and deployed <= pool and newest == self.seenNewest
                    and self.iterationsSincePick < self.pfsp.reselectEvery):
                self.iterationsSincePick += 1
                return
            self.iterationsSincePick = 0

            # The agent only ever improves, so win rates measured against younger
            # selves are optimistic about the opponent - drift unplayed versions'
            # estimates up and let explore keep re-measuring them
            for v in versions:
                if v["timesteps"] not in deployed and v["winRate"] is not None:
                    v["winRate"] += self.pfsp.stalenessRate * (1 - v["winRate"])

            # Without replacement, so each re-pick deploys distinct versions
            picked = self.sample(versions)

        self.deploy(picked)
        self.seenNewest = newest
        self.reportDeployed(report, announce=True)

    def deploy(self, picked):
        if not picked:
            # No versions to play (or no past games at all, e.g. render mode's
            # single self-play game) - the collect loop skips empty group lists
            self.groups = []
            return
        # Contiguous, near-equal game chunks; a re-picked version keeps its old
        # actor (and CUDA graph) when its chunk is unchanged
        chunks = np.array_split(self.gameIdx, len(picked))
        groups = []
        for chunk, version in zip(chunks, picked):
            prev = next((g for g in self.groups if g.ts == version["timesteps"]
                         and np.array_equal(g.gameIdx, chunk)), None)
            if prev is not None:
                groups.append(prev)
                continue
            playerIdx = self.playerIdx[np.isin(self.gamePlayers, chunk)]
            groups.append(OpponentGroup(version["timesteps"], chunk, playerIdx, makeActorFor(
                self.makePolicy(version["models"]), len(playerIdx),
                self.envSet.obsSize, self.envSet.numActions)))
        self.groups = groups

    # Weighted sampling without replacement from the priority distribution
    def sample(self, versions):
        k = min(self.pfsp.numOpponents, len(versions), len(self.gameIdx))
        idx = self.rng.choice(len(versions), size=k, replace=False, p=self.priorities(versions))
        return [versions[int(i)] for i in idx]

    def reportDeployed(self, report, announce=False):
        if report is None or not self.groups:
            return
        byTs = {v["timesteps"]: v for v in (self.versions.versions if self.versions else [])}
        report["Opponent Versions"] = "+".join(self.shortTs(g.ts) for g in self.groups)
        rates = [byTs[g.ts]["winRate"] for g in self.groups
                 if g.ts in byTs and byTs[g.ts]["winRate"] is not None]
        if rates:
            report["Opponent Win Rate"] = float(np.mean(rates))
        if announce:
            parts = []
            for g in self.groups:
                v = byTs.get(g.ts)
                note = (f" (agent win rate {v['winRate']:.0%} over {v['games']} games)"
                        if v is not None and v["winRate"] is not None else "")
                parts.append(f"{self.shortTs(g.ts)}{note}")
            print("PastOpponents: now playing " + ", ".join(parts))

    @staticmethod
    def shortTs(ts):
        return f"{ts / 1e6:.1f}M" if ts >= 1e6 else f"{ts / 1e3:.0f}k"

    # Sampling distribution: (1 - explore) spread over priorities plus explore kept
    # uniform, so stale and unmeasured versions keep coming back for re-measurement
    def priorities(self, versions):
        pfsp = self.pfsp
        weights = np.array([
            1 if v["winRate"] is None else np.clip(
                (pfsp.easyWinRate - v["winRate"]) / (pfsp.easyWinRate - pfsp.hardWinRate), 0, 1)
            for v in versions])
        probs = np.full(len(versions), pfsp.explore / len(versions))
        if weights.sum() > 0:
            probs += (1 - pfsp.explore) * weights / weights.sum()
        return probs / probs.sum()

    # Win/loss tracking: goal-terminal past-opponent games decide a winner by ball
    # position (same read as PolicyVersions' skill matches); truncations have none
    def recordOutcomes(self, envSet, report):
        byTs = {v["timesteps"]: v for v in self.versions.versions} if self.versions else {}
        stats = None
        for g in self.groups:
            version = byTs.get(g.ts)
            if version is None:
                continue  # Evicted from the pool; refresh() re-picks next iteration
            ended = g.gameIdx[envSet.terminals[g.gameIdx] == 1]
            if not len(ended):
                continue
            if stats is None:  # Only paid on the rare steps where a game ended
                stats = envSet.getStats()
            won = stats["ballPos"][ended, 1] >= 0  # Ball in orange's goal = the version conceded
            winRate = version["winRate"]
            for result in won:
                winRate = float(result) if winRate is None else winRate + self.pfsp.ema * (result - winRate)
            version["winRate"] = float(winRate)
            version["games"] += len(ended)
        self.reportDeployed(report)
