import json
import os
import shutil
from dataclasses import dataclass
from uuid import uuid4

import numpy as np
import torch

import sim
from .checkpoint import atomicJson, atomicTorchSave
from .externals import ExternalsMixin
from .opponents import shortTs
from .skillmatch import SkillMatchMixin


@dataclass
class SkillTrackerConfig:
    enabled: bool = False

    # Games used for rating, don't put this much higher than your CPU thread count
    numArenas: int = 16
    # Worker threads of the rating envs' own pool. Their own, not the training envs'
    # shared one: in overlap mode the matches step while the collector does, and on
    # a shared pool each side's waits covered the other's jobs (plus a lost wakeup
    # in the pool that could freeze training for good)
    numThreads: int = 4

    simTime: float = 45  # Seconds simulated per rating run/game
    maxSimTime: float = 240

    updateInterval: int = 16  # Iterations between rating runs
    # Bradley-Terry: virtual games (split 50/50) between consecutive snapshot periods.
    # Keeps unbeaten snapshots finite; higher values pull neighbouring ratings together
    priorGames: float = 2
    initialRating: float = 0  # Rating the first snapshot period is pinned at

    # Off by default since learning optimizes the random policy
    deterministic: bool = False

    # Rating games otherwise only end on a goal. A stalled kickoff (nobody goes for
    # the ball - common early in a run) or a stuck ball then froze that arena
    # forever: it never reset, carried into every later match, and the ratings
    # stopped moving. These truncate such games back to a fresh kickoff (no rating
    # change). 0 disables either one
    noTouchTimeout: float = 15  # Seconds without any ball touch
    gameTimeout: float = 120  # Seconds since kickoff without a goal


def modeName(teams):
    counts = [(teams == 0).sum(), (teams == 1).sum()]
    return f"{min(counts)}v{max(counts)}"


# Saved copies of the policy every tsPerVersion steps & Bradley-Terry Elo ratings from
# games against them. Every goal is kept as a head-to-head result and all ratings are
# refitted jointly. The rated players are snapshot periods ("nodes"): the live agent
# plays as liveNode, and the version saved at the end of a period takes that node.
# shortcut: weights drift within one tsPerVersion period but are rated as one player;
# shorten tsPerVersion if that's too coarse
class PolicyVersions(SkillMatchMixin, ExternalsMixin):
    def __init__(self, learner, makeEnv):
        self.learner = learner
        self.ppo = learner.ppo
        cfg = learner.cfg
        self.skill = cfg.skillTracker
        self.folder = os.path.join(cfg.checkpointFolder, "policy_versions")
        self.versions = []  # dicts of timesteps, models, node
        self.curRatings = {}  # mode -> live rating
        self.liveNode = 0
        self.results = {}  # mode -> {"a-b": [wins of node a, wins of node b]}, a < b
        self.anchors = {}  # mode -> rating node 0 is pinned at (default initialRating)
        self.fits = {}  # mode -> (ratings, covariance) by node, from the last refit
        self.iterationsSinceRan = 0
        self.curGoals = 0
        # (old version dict, new team, sim time) when the last run needs more goals.
        # The dict itself, not an index - pruning shifts indices and would silently
        # credit the resumed match to a different version
        self.continuation = None
        # CUDA-graphed actors for the rating games, keyed (version id or "live",
        # player count, temperature). The live one reads the training weights in
        # place, so it's captured once for the run
        self.skillActors = {}

        if self.skill.enabled:
            def skillMakeEnv(idx):
                env = makeEnv(idx)
                env.rewards = []
                env.terminals = [sim.GoalScoreCondition()]
                # Truncations (terminal 2), so terminal 1 stays exactly "goal"
                if self.skill.noTouchTimeout > 0:
                    env.terminals.append(sim.NoTouchCondition(self.skill.noTouchTimeout))
                if self.skill.gameTimeout > 0:
                    env.terminals.append(sim.TimeoutCondition(self.skill.gameTimeout))
                env.mutator = sim.FuzzedKickoffMutator()
                return env

            self.envSet = sim.EnvSet([skillMakeEnv(i) for i in range(self.skill.numArenas)], cfg.tickSkip, cfg.actionDelay, False,
                                     numThreads=max(1, self.skill.numThreads))
            starts = self.envSet.arenaPlayerStartIdx
            self.playerGame = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, self.envSet.numPlayers)))
            self.teams = self.envSet.getStats()["team"]
            self.gameModes = [modeName(self.teams[self.playerGame == g]) for g in range(len(starts))]

    def add(self, timesteps, prune=True, node=None):
        # winRate/games: the live agent's head-to-head vs this snapshot (PFSP;
        # None = unmeasured, the PastOpponentManager fills them in as games finish).
        # id: lineage marker - versions recreated at a reused timestep (resume from
        # an older checkpoint, manual rollback) carry a new id, so save() rewrites
        # their policy.pt instead of trusting the stale one
        self.versions.append({"timesteps": timesteps, "id": uuid4().hex, "models": self.ppo.copyPolicy(),
                              "node": node, "winRate": None, "games": 0})
        # External opponents (which carry no "timesteps") stay in front in config
        # order; they're never sorted against the regular versions and the pruning
        # below only ever cuts regulars - externals are an explicit config choice,
        # not run history
        externals = [v for v in self.versions if v.get("external")]
        regular = [v for v in self.versions if not v.get("external")]
        regular.sort(key=lambda v: v["timesteps"])
        self.versions = externals + regular
        if prune:
            self.prune()

    # Shrinks the regular versions to cfg.maxOldVersions (0 keeps everything)
    def prune(self):
        maxOld = self.learner.cfg.maxOldVersions
        if maxOld <= 0:
            return
        regular = [v for v in self.versions if not v.get("external")]
        while len(regular) > maxOld:
            victim = self.evictionVictim(regular)
            # Identity, not list.remove's ==: the dicts hold tensors
            regular = [v for v in regular if v is not victim]
            self.versions = [v for v in self.versions if v is not victim]
            if self.learner.cfg.evictBeatenVersions:
                rate = victim["winRate"]
                print(f"PolicyVersions: pool full ({maxOld}), dropping {shortTs(victim['timesteps'])}"
                      + (f" (agent win rate {rate:.0%} over {victim['games']} games)"
                         if rate is not None and victim["games"] >= self.learner.cfg.evictMinGames
                         else " (oldest, none measured enough)"))

    # Which regular version leaves a full pool. Default: the oldest. With
    # cfg.evictBeatenVersions: the one the live agent beats most (highest tracked
    # win rate), among versions measured over at least evictMinGames games - a
    # 1-game EMA is just 0 or 1. The newest snapshot (just added, unmeasured) and
    # the version an unfinished skill-tracker match is still playing are never
    # picked; if nothing qualifies it falls back to the oldest so the pool stays
    # bounded. An evicted version's results stay in the skill history, so the other
    # ratings are unaffected
    def evictionVictim(self, regular):
        cfg = self.learner.cfg
        cont = self.continuation[0] if self.continuation else None
        protected = lambda v: v is regular[-1] or v is cont
        if cfg.evictBeatenVersions:
            measured = [v for v in regular if not protected(v) and v["winRate"] is not None
                        and v["games"] >= cfg.evictMinGames]
            if measured:
                return max(measured, key=lambda v: v["winRate"])
        return next((v for v in regular if not protected(v)), regular[0])

    def onIteration(self, report, totalTimesteps, prevTimesteps):
        cfg = self.learner.cfg
        if totalTimesteps // cfg.tsPerVersion > prevTimesteps // cfg.tsPerVersion or prevTimesteps == 0:
            self.add(totalTimesteps, node=self.liveNode)
            self.liveNode += 1

        if self.skill.enabled:
            self.iterationsSinceRan += 1
            if self.iterationsSinceRan >= self.skill.updateInterval and self.versions:
                self.iterationsSinceRan = 0
                self.runSkillMatches(report)

    def save(self):
        os.makedirs(self.folder, exist_ok=True)
        kept = {v["timesteps"] for v in self.versions if not v.get("external")}
        for name in os.listdir(self.folder):
            if name.isdigit() and int(name) not in kept:
                try:
                    shutil.rmtree(os.path.join(self.folder, name))
                except OSError as e:
                    # Locked file etc.: warn and retry at the next save, not a crash
                    print(f"PolicyVersions: couldn't prune old version {name} ({e!r}), will retry next save")

        for version in self.versions:
            if version.get("external"):
                continue  # Weights live wherever the config points; only stats are ours (below)
            folder = os.path.join(self.folder, str(version["timesteps"]))
            os.makedirs(folder, exist_ok=True)
            statsPath = os.path.join(folder, "stats.json")
            # policy.pt is the expensive write (large state dicts) and its weights
            # never change for a given version id: skip it when the folder already
            # holds the same lineage. stats.json always refreshes (win rates move)
            rewrite = True
            try:
                with open(statsPath) as f:
                    rewrite = json.load(f).get("id") != version["id"]
            except (OSError, json.JSONDecodeError):
                pass  # Missing/corrupt stats: rewrite everything below

            if rewrite:
                atomicTorchSave({name: model.state_dict() for name, model in version["models"].items()},
                                os.path.join(folder, "policy.pt"))
            atomicJson({"id": version["id"], "node": version["node"],
                        "winRate": version["winRate"], "games": version["games"],
                        "staleness": version.get("staleness", 0)}, statsPath)

        # External opponents' PFSP stats, keyed by content hash so they survive
        # restarts (their weights are never copied in here). Non-digit filename,
        # invisible to load()'s digit-folder scan and the pruning above
        extStats = {v["id"]: {"winRate": v["winRate"], "games": v["games"]}
                    for v in self.versions if v.get("external")}
        atomicJson(extStats, os.path.join(self.folder, "external_stats.json"))

    # Renames a version folder that can't join the pool to <name>-<why>: nothing is
    # deleted, and the non-digit name hides it from load() and save()'s pruning.
    # A failed rename raises, since save() would delete the folder left in place
    def setAside(self, name, why):
        folder = os.path.join(self.folder, name)
        target = f"{folder}-{why}"
        n = 1
        while os.path.exists(target):
            n += 1
            target = f"{folder}-{why}{n}"
        os.rename(folder, target)
        print(f'PolicyVersions: moved version {name} to "{target}"')

    def load(self, curTimesteps):
        if not os.path.isdir(self.folder):
            return
        names = sorted((n for n in os.listdir(self.folder) if n.isdigit()), key=int)
        if curTimesteps == 0:
            # Fresh model: saved versions belong to another model, move them out of
            # the way so the pool starts over instead of crashing
            if names:
                print(f"PolicyVersions: fresh model, setting aside {len(names)} stale saved versions")
                for name in names:
                    self.setAside(name, "stale")
            return
        # Everything on disk is loaded unpruned (save() only keeps the pool, so this
        # is at most maxOldVersions unless it was lowered), then pruned once the
        # stats are in - eviction by win rate needs them
        for name in names:
            timesteps = int(name)
            folder = os.path.join(self.folder, name)
            if timesteps > curTimesteps:
                print(f"PolicyVersions: version {timesteps} is newer than the loaded model ({curTimesteps})")
                self.setAside(name, "newer")
                continue
            self.add(timesteps, prune=False)
            version = next(v for v in self.versions if v["timesteps"] == timesteps)
            try:
                # cpu first: deserializing can't hit device OOM, load_state_dict copies over
                state = torch.load(os.path.join(folder, "policy.pt"), map_location="cpu")
                for modelName, model in version["models"].items():
                    model.load_state_dict(state[modelName])
                with open(os.path.join(folder, "stats.json")) as f:
                    state = json.load(f)
                version["node"] = state.get("node")  # None: saved before Bradley-Terry
                # Older saves predate PFSP; missing win-rate data just means unmeasured
                version["winRate"] = state.get("winRate")
                version["games"] = state.get("games", 0)
                version["staleness"] = state.get("staleness", 0)
            except Exception as e:
                # Out of memory and file access errors (locked, permissions) are
                # transient: stop instead of dropping a good version. A missing file
                # is a half-written save
                if isinstance(e, torch.cuda.OutOfMemoryError) or (
                        isinstance(e, OSError) and not isinstance(e, FileNotFoundError)):
                    raise
                # Corrupt or an old architecture: it can't load, so don't block the run
                print(f"PolicyVersions: failed to load version {timesteps} ({e!r}), skipping it")
                self.versions.remove(version)
                self.setAside(name, "corrupt")
        # Versions saved by the old tracker get nodes in timestep order; liveNode
        # stays above every version either way
        for version in self.versions:
            if version.get("external"):
                continue
            if version["node"] is None:
                version["node"] = self.liveNode
            self.liveNode = max(self.liveNode, version["node"] + 1)
        self.prune()
        print(f"Loaded {len(self.versions)} policy versions")
