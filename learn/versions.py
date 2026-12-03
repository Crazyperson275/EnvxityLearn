import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from uuid import uuid4

import numpy as np
import torch

import sim
from . import bradleyterry, galactus
from .distill import makeObsAdapter
from .opponents import StaticPolicy, shortTs
from .ppo import GraphedActor, loadPPO, makeActorFor, policyProbs, sampleActions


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
    noTouchTimeout: float = 15  # Seconds without any ball touch (training uses NoTouchCondition(15))
    gameTimeout: float = 120  # Seconds since kickoff without a goal


# StaticPolicy with the skill tracker's deterministic switch, for makeActorFor
class SkillPolicy(StaticPolicy):
    def __init__(self, models, device, useFP16, temperature, deterministic):
        super().__init__(models, device, useFP16, temperature)
        self.deterministic = deterministic

    @torch.no_grad()
    def act(self, obs, masks):
        return sampleActions(policyProbs(self.models, obs, masks, self.temperature), self.deterministic)


def modeName(teams):
    counts = [(teams == 0).sum(), (teams == 1).sum()]
    return f"{min(counts)}v{max(counts)}"


# Saved copies of the policy every tsPerVersion steps & Bradley-Terry Elo ratings from
# games against them. Every goal is kept as a head-to-head result and all ratings are
# refitted jointly. The rated players are snapshot periods ("nodes"): the live agent
# plays as liveNode, and the version saved at the end of a period takes that node.
# shortcut: weights drift within one tsPerVersion period but are rated as one player;
# shorten tsPerVersion if that's too coarse
class PolicyVersions:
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

    # One goal between the live agent and the version at oldNode
    def recordGoal(self, mode, oldNode, liveWon):
        pair = self.results.setdefault(mode, {}).setdefault(f"{oldNode}-{self.liveNode}", [0, 0])
        pair[1 if liveWon else 0] += 1

    # Refits every mode from the full history
    def refit(self):
        for mode, results in self.results.items():
            ratings, cov = bradleyterry.fit(results, self.liveNode + 1,
                                            self.anchors.get(mode, self.skill.initialRating),
                                            self.skill.priorGames)
            self.fits[mode] = ratings, cov
            self.curRatings[mode] = float(ratings[self.liveNode])

    # Games recorded for the current period
    def liveGames(self, mode):
        suffix = f"-{self.liveNode}"
        return sum(sum(wins) for key, wins in self.results.get(mode, {}).items() if key.endswith(suffix))

    def skillState(self):
        return {"liveNode": self.liveNode, "results": self.results, "anchors": self.anchors}

    # From a checkpoint's stats.json, before load() brings in the versions
    def loadSkillState(self, stats):
        self.curRatings = stats.get("skillRatings", {})
        history = stats.get("skillHistory")
        if history is None:
            # Online-Elo save: it has no results to fit, so only the scale carries over
            self.anchors = dict(self.curRatings)
            if self.curRatings:
                print("PolicyVersions: checkpoint predates Bradley-Terry ratings, starting a new "
                      "result history anchored at its live rating")
            return
        self.liveNode = history["liveNode"]
        self.results = history["results"]
        self.anchors = history["anchors"]

    @torch.no_grad()
    def runSkillMatches(self, report):
        skill, envSet, rng = self.skill, self.envSet, self.learner.rng
        old = None
        if self.continuation:
            cand, newTeam, totalSimTime = self.continuation
            # Identity, not ==: the dicts hold tensors, equality would raise on them
            if any(cand is v for v in self.versions):
                old = cand
            else:
                print(" > Continuation version left the pool, starting a fresh match")
        if old is None:
            # Only this run's own snapshots get rated: externals would make the live
            # agent's rating history depend on which extra models were configured,
            # and their obs may need a projection this match loop doesn't apply
            cands = [v for v in self.versions if not v.get("external")]
            if not cands:
                print(" > Only external opponents in the pool, skipping skill matches")
                return
            old = cands[int(rng.integers(len(cands)))]
            newTeam = int(rng.integers(2))
            totalSimTime = 0
            # A fresh pairing starts from clean kickoffs in every arena: reset()
            # only re-kicks arenas whose game ended, so mid-play states from the
            # previous match (another version, maybe the other side) would carry in.
            # Marking them truncated writes through the C++ view, like the
            # learner's staggered first episodes
            envSet.terminals[:] = 2
            envSet.reset()
            # Goals count per match: a continuation whose version left the pool
            # used to hand its goal count to the fresh match
            self.curGoals = 0
        self.continuation = None

        isNew = self.teams == newTeam
        newIdx, oldIdx = np.flatnonzero(isNew), np.flatnonzero(~isNew)
        sides = [(self.skillActor("live", self.ppo.models, len(newIdx)), newIdx),
                 (self.skillActor(old["id"], old["models"], len(oldIdx)), oldIdx)]
        print(f"Running skill matches (simTime={skill.simTime})...")
        matchStart = time.perf_counter()
        prevRatings = dict(self.curRatings)

        stepTime = self.learner.cfg.tickSkip / 120
        t = 0
        while t < skill.simTime and totalSimTime < skill.maxSimTime and self.curGoals < envSet.numGames:
            envSet.reset()
            obs, masks = envSet.obs, envSet.actionMasks
            # Graph replays (the eager forwards were launch-bound: ~2.5ms of a
            # ~2.6ms step at 16 arenas). Fancy indexing copies, so the views can be
            # read before stepFirstHalf
            inputs = [(actor, idx, obs[idx], masks[idx]) for actor, idx in sides]
            actions = np.empty(envSet.numPlayers, np.int32)
            if all(isinstance(actor, GraphedActor) for actor, _ in sides):
                # Both replays queued, then one sync, with the first half running meanwhile
                for actor, _, sideObs, sideMasks in inputs:
                    actor.launch(sideObs, sideMasks)
                envSet.stepFirstHalf()
                torch.cuda.current_stream().synchronize()
                for actor, idx, _, _ in inputs:
                    actions[idx] = actor.fetch()[0]
            else:
                envSet.stepFirstHalf()
                for actor, idx, sideObs, sideMasks in inputs:
                    actions[idx] = actor(sideObs, sideMasks)[0]
            envSet.stepSecondHalf(actions)

            # Only read the ball on the rare passes where a goal actually ended a
            # game (the same lazy pattern as recordOutcomes). GoalScoreCondition
            # is the skill envs' only non-truncation terminal (skillMakeEnv above;
            # its timeouts end games as terminal 2), so terminal==1 rows are
            # precisely the goalScored games - keep that in sync if the terminal
            # list ever grows
            goals = np.flatnonzero(envSet.terminals == 1)
            if len(goals):
                ballPos = envSet.getBallPos()
                for g in goals:
                    ballY = ballPos[g, 1]
                    concededTeam = 0 if ballY < 0 else 1
                    self.recordGoal(self.gameModes[g], old["node"], concededTeam != newTeam)
                    self.curGoals += 1

            t += stepTime
            totalSimTime += stepTime

        self.refit()
        for mode, rating in self.curRatings.items():
            delta = rating - prevRatings.get(mode, skill.initialRating)
            print(f" > {mode} = {rating:.2f} ({delta:+.2f})")
            report["Rating/" + mode] = rating
        print(f" > Skill matches took {time.perf_counter() - matchStart:.1f}s")

        if self.curGoals < envSet.numGames and totalSimTime < skill.maxSimTime:
            # Not enough goals yet, the same versions keep playing from here next time
            print(f" > Forcing continuation ({self.curGoals}/{envSet.numGames})")
            self.continuation = (old, newTeam, totalSimTime)
        else:
            self.curGoals = 0

    # Graph-captured actor for one side of the rating games. Old versions' graphs
    # are dropped once they're no longer the latest pairing (a capture is cheap
    # next to a match, a stale one would pin the version's weights)
    def skillActor(self, versionId, models, numPlayers):
        ppo = self.ppo
        key = (versionId, numPlayers, ppo.cfg.policyTemperature)
        actor = self.skillActors.get(key)
        if actor is None:
            if versionId != "live":
                for k in [k for k in self.skillActors if k[0] != "live"]:
                    del self.skillActors[k]
            actor = makeActorFor(SkillPolicy(models, ppo.device, ppo.useFP16, ppo.cfg.policyTemperature,
                                             self.skill.deterministic),
                                 numPlayers, self.envSet.obsSize, self.envSet.numActions)
            self.skillActors[key] = actor
        return actor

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
                # Renamed into place so a crash mid-save (or render mode reading at
                # the same time) can never see a half-written file
                path = os.path.join(folder, "policy.pt")
                torch.save({name: model.state_dict() for name, model in version["models"].items()}, path + ".tmp")
                os.replace(path + ".tmp", path)
            with open(statsPath + ".tmp", "w") as f:
                json.dump({"id": version["id"], "node": version["node"],
                           "winRate": version["winRate"], "games": version["games"],
                           "staleness": version.get("staleness", 0)}, f, indent=4)
            os.replace(statsPath + ".tmp", statsPath)

        # External opponents' PFSP stats, keyed by content hash so they survive
        # restarts (their weights are never copied in here). Non-digit filename,
        # invisible to load()'s digit-folder scan and the pruning above
        extStats = {v["id"]: {"winRate": v["winRate"], "games": v["games"]}
                    for v in self.versions if v.get("external")}
        extPath = os.path.join(self.folder, "external_stats.json")
        with open(extPath + ".tmp", "w") as f:
            json.dump(extStats, f, indent=4)
        os.replace(extPath + ".tmp", extPath)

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

    @staticmethod
    def fileHash(path):
        # Identity of an external opponent across restarts: the model file's content,
        # deliberately not its path, so moving/renaming a model keeps its tracked
        # win rate and the same model listed twice (or copied) is detected as one
        hash = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                hash.update(chunk)
        return hash.hexdigest()

    # Loads the previously trained models from cfg.externalOpponents (paths to a
    # models.pt or its checkpoint folder) as extra pool entries the
    # PastOpponentManager mixes into its PFSP sampling. Each keeps its own
    # architecture and obs size; a 1v1 model in a bigger env plays through the same
    # obs projection distillation uses (each player independently: self + the
    # opponent nearest the ball, no teammate awareness). Should point at frozen
    # checkpoints - a models.pt an active run is still writing changes its content
    # hash (and with it the attached stats) on every save
    #
    # kind="exploiter": published main-exploiter snapshots (learn/exploiter.py,
    # <checkpointFolder>/exploiters/<mainTs>/). Same external machinery (hash
    # identity, persisted stats, never pruned with the regular versions or rated),
    # plus an "exploiter" flag for PFSPConfig.exploiterFloor and pruneExploiters()
    def loadExternal(self, paths, kind="external"):
        envSet = self.learner.envSet
        playersPerGame = envSet.numPlayers // len(envSet.arenaPlayerStartIdx)
        envVersions = {"obs": envSet.obsVersion, "actionTable": envSet.actionTableHash}

        # PFSP stats tracked against previous externals, keyed by content hash
        savedStats = {}
        try:
            with open(os.path.join(self.folder, "external_stats.json")) as f:
                savedStats = json.load(f)
        except (OSError, json.JSONDecodeError):
            pass  # First run with externals, or a corrupt write: they start unmeasured

        for path in paths:
            if galactus.isGalactusFolder(path):
                self.loadGalactus(path, savedStats)
                continue
            file = os.path.join(path, "models.pt") if os.path.isdir(path) else path
            id = self.fileHash(file)
            if any(v.get("external") and v["id"] == id for v in self.versions):
                print(f'ExternalOpponents: "{path}" is already in the pool, skipping')
                continue

            ppo = loadPPO(file, self.ppo.device, envSet.numActions,
                          envSet.obsQuerySize, envSet.obsTokenSize, envVersions,
                          label=f'External opponent "{path}"')

            # Only an exact obs match or a 1v1->bigger AdvancedObs projection can
            # play here: a model needing more inputs than the env provides (a 2v2
            # model in a 1v1 env) can't be fed, and there's no projection for
            # intermediate team sizes either (makeObsAdapter raises with the sizes)
            adapter = None
            if ppo.obsSize != envSet.obsSize:
                # (an EnvixityObsPadded model in an AdvancedObs env is the exception:
                # its obs is lifted from the env's)
                if ppo.obsSize > envSet.obsSize and not str(envSet.obsVersion).startswith("advancedobs:"):
                    raise RuntimeError(
                        f'External opponent "{path}" needs {ppo.obsSize} obs dims but the env '
                        f"provides {envSet.obsSize} - a larger-obs model can't play in this env")
                # Returns an adapter here (sizes differ) or raises: only 1v1 models
                # have a projection, anything else mismatches the layout math
                adapter = makeObsAdapter(envSet.obsSize, playersPerGame, ppo.obsSize,
                                         context="ExternalOpponents",
                                         studentObsVersion=envSet.obsVersion)
                if ppo.cfg.attention:
                    raise RuntimeError(
                        f'External opponent "{path}": cross-team-size projection '
                        "isn't supported for attention obs")

            # Checkpoint folders are timestep-named, which reads nicely as a label
            base = os.path.basename(os.path.dirname(file)) or os.path.splitext(os.path.basename(file))[0]
            name = shortTs(int(base)) if base.isdigit() else base
            exploiter = kind == "exploiter"
            if exploiter:
                # exploiters/<mainTs>[_n]: labelled by the main timestep it was trained against
                digits, _, suffix = base.partition("_")
                name = "X" + (shortTs(int(digits)) if digits.isdigit() else base) + (f"_{suffix}" if suffix else "")
            saved = savedStats.get(id, {})
            self.versions.append({
                "id": id, "models": {k: v for k, v in ppo.models.items() if k != "critic"},
                "winRate": saved.get("winRate"), "games": saved.get("games", 0),
                "external": True, "exploiter": exploiter, "path": os.path.dirname(file),
                "name": name, "obsSize": ppo.obsSize,
                "temperature": ppo.cfg.policyTemperature, "adapter": adapter})
            rate = ("unmeasured" if saved.get("winRate") is None
                    else f"agent win rate {saved['winRate']:.0%} over {saved['games']} games")
            print(f'{"Exploiters" if exploiter else "ExternalOpponents"}: loaded "{name}" from "{path}" '
                  f"(obs {ppo.obsSize}, {'projected' if adapter else 'direct'}, {rate})")

    # GalactusV2 (see galactus.py): an external with its own obs builder and decision
    # rate, so none of the obs checks or projections above apply
    def loadGalactus(self, path, savedStats):
        envSet = self.learner.envSet
        id = galactus.fileHash(path)
        if any(v.get("external") and v["id"] == id for v in self.versions):
            print(f'ExternalOpponents: "{path}" is already in the pool, skipping')
            return
        playersPerGame = envSet.numPlayers // len(envSet.arenaPlayerStartIdx)
        if envSet.numActions != galactus.NUM_ACTIONS or playersPerGame > 2 * galactus.MAX_TEAM_SIZE:
            raise RuntimeError(f"{galactus.NAME} needs LookupTableAction and at most "
                               f"{galactus.MAX_TEAM_SIZE}v{galactus.MAX_TEAM_SIZE}")
        galactus.timing(envSet.tickSkip, envSet.actionDelay)  # Fail at startup, not at deploy
        ppo = self.ppo
        deterministic = self.learner.cfg.galactusDeterministic
        saved = savedStats.get(id, {})
        self.versions.append({
            "id": id, "models": galactus.loadModels(path, ppo.device),
            "winRate": saved.get("winRate"), "games": saved.get("games", 0),
            "external": True, "exploiter": False, "path": path, "name": galactus.NAME,
            "obsSize": galactus.OBS_SIZE, "temperature": 1.0, "adapter": None,
            "galactus": True, "deterministic": deterministic})
        rate = ("unmeasured" if saved.get("winRate") is None
                else f"agent win rate {saved['winRate']:.0%} over {saved['games']} games")
        print(f'ExternalOpponents: loaded {galactus.NAME} from "{path}" '
              f"({'deterministic' if deterministic else 'sampled'} actions, {rate})")

    # Caps the published exploiters in the pool: retires the one the live agent
    # beats most (over >= minGames games), else the oldest; never the newest. The
    # retired folder moves to retiredFolder so a restart doesn't load it again
    def pruneExploiters(self, maxInPool, minGames, retiredFolder):
        if maxInPool <= 0:
            return
        while True:
            exploiters = [v for v in self.versions if v.get("exploiter")]
            if len(exploiters) <= maxInPool:
                return
            candidates = exploiters[:-1]  # Load order = publish order, newest last
            measured = [v for v in candidates if v["winRate"] is not None and v["games"] >= minGames]
            victim = max(measured, key=lambda v: v["winRate"]) if measured else candidates[0]
            rate = victim["winRate"]
            self.retireExploiter(victim, retiredFolder,
                                 f"pool full ({maxInPool})"
                                 + (f", agent win rate {rate:.0%} over {victim['games']} games" if victim in measured
                                    else ", oldest, none measured enough"))

    # Retire every exploiter the main agent now beats at >= retireWinRate over
    # >= minGames games (it has nothing left to teach). Returns how many were retired
    def retireBeaten(self, retireWinRate, minGames, retiredFolder):
        beaten = [v for v in self.versions if v.get("exploiter") and v["winRate"] is not None
                  and v["games"] >= minGames and v["winRate"] >= retireWinRate]
        for v in beaten:
            self.retireExploiter(v, retiredFolder,
                                 f"beaten, agent win rate {v['winRate']:.0%} over {v['games']} games")
        return len(beaten)

    def retireExploiter(self, victim, retiredFolder, why):
        self.versions = [v for v in self.versions if v is not victim]
        print(f"Exploiters: retiring {victim['name']} ({why})")
        try:
            os.makedirs(retiredFolder, exist_ok=True)
            target = os.path.join(retiredFolder, os.path.basename(victim["path"]))
            if os.path.exists(target):
                shutil.rmtree(target, ignore_errors=True)
            shutil.move(victim["path"], target)
        except OSError as e:
            print(f"Exploiters: couldn't move {victim['path']} to retired ({e!r}), it reloads next start")
