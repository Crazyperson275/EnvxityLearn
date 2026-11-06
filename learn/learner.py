import contextlib
import glob
import json
import math
import msvcrt
import os
import random
import shutil
import socket
import time
from dataclasses import dataclass, field

import numpy as np
import torch

import sim
from .entropy import EntropyController, EntropyControllerConfig
from .kl import KLController, KLControllerConfig
from .metrics import Report, Wandb
from .opponents import PastOpponentManager
from .ppo import PPO, PPOConfig
from .rewardschedule import RewardScheduler
from .transfer import transferLoad
from .versions import PolicyVersions, SkillTrackerConfig


projectFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
renderAddress = ("127.0.0.1", 9273)  # RocketSimVis's default port


@dataclass
class LearnerConfig:
    numGames: int = 300

    tickSkip: int = 8
    actionDelay: int = 7

    # Plays the newest save in RocketSimVis instead of training, switching to newer saves as they appear
    renderMode: bool = False
    renderTimeScale: float = 1.2  # 2 = twice real speed

    # Extra per-step reward data for the reward panel in RocketSimVis.
    # Always on in render mode; this flag turns it on during training too.
    vizRewards: bool = False

    ppo: PPOConfig = field(default_factory=PPOConfig)

    # Checkpoints are saved here as timestep-numbered subfolders, empty disables saving
    checkpointFolder: str = "checkpoints"
    tsPerSave: int = 1_000_000
    checkpointsToKeep: int = 8

    randomSeed: int = -1  # -1 uses the current time
    device: str = "auto"  # auto, cuda or cpu

    standardizeReturns: bool = True
    maxReturnSamples: int = 150

    addRewardsToMetrics: bool = True
    maxRewardSamples: int = 50  # Games sampled per step for reward metrics
    rewardSampleRandInterval: int = 8  # Reward metrics are sampled on about 1 in this many steps

    # Saved copies of the policy, needed for the skill tracker
    savePolicyVersions: bool = False
    tsPerVersion: int = 25_000_000
    maxOldVersions: int = 32

    # Elo ratings from games against old versions (turns on savePolicyVersions)
    skillTracker: SkillTrackerConfig = field(default_factory=SkillTrackerConfig)

    # Fraction of games where the orange side plays a random saved policy version
    # instead of the live policy (turns on savePolicyVersions). Those players' steps
    # aren't trained on, so trained steps per iteration drop by about half this fraction
    pastOpponentChance: float = 0

    # Truncates every game's first episode at a random step when a fresh EnvSet is
    # made, spreading episode phases (all arenas start synchronized and near-constant
    # episode lengths keep whole waves of them terminating on the same step forever,
    # which makes collect() overshoot timestepsPerIteration by up to a full wave)
    staggerFirstEpisodes: bool = True

    # Reward weight schedules: {rewardName: (startWeight, endWeight, endSteps)},
    # linear over totalTimesteps, held at endWeight afterwards. Names come from the
    # reward classes (ZeroSumReward passes through to the wrapped reward) and unknown
    # names are a startup error. Empty = weights stay whatever makeEnv set
    rewardSchedules: dict = field(default_factory=dict)

    # Adapts ppo.entropyScale each iteration to track a scheduled entropy target
    entropyController: EntropyControllerConfig = field(default_factory=EntropyControllerConfig)

    # Adapts the LR each iteration to hold Mean KL Divergence at klTarget,
    # as a bounded multiplier on top of the decay-scheduled LR
    klController: KLControllerConfig = field(default_factory=KLControllerConfig)

    # Warm-start a fresh run with a previous model's weights (path to a models.pt or
    # its checkpoint folder, relative paths resolve from the project folder).
    # Weights only - optimizer/schedules/stats all start fresh. Ignored when resuming
    transferFrom: str = ""

    sendMetrics: bool = True  # wandb
    metricsProjectName: str = "rlmind"
    metricsGroupName: str = "unnamed-runs"
    metricsRunName: str = "rlmind-run"

    collisionMeshesPath: str = os.path.join(projectFolder, "collision_meshes")


class WelfordStat:
    def __init__(self):
        self.mean = 0.0
        self.var = 0.0
        self.count = 0

    def increment(self, samples):
        for sample in samples:
            delta = float(sample) - self.mean
            deltaN = delta / (self.count + 1)
            self.mean += deltaN
            self.var += delta * deltaN * self.count
            self.count += 1

    def std(self):
        if self.count < 2:
            return 1.0
        var = self.var / (self.count - 1)
        return math.sqrt(var) if var != 0 else 1.0


displayRows = [
    "Average Step Reward",
    "Policy Entropy",
    "-Entropy Scale",
    "-Entropy Target",
    "Mean KL Divergence",
    "SB3 Clip Fraction",
    "Explained Variance",
    "Policy LR",
    "-LR Decay Factor",
    "-KL LR Factor",
    "",
    "Policy Update Magnitude",
    "Critic Update Magnitude",
    "Shared Head Update Magnitude",
    "",
    "Collection Steps/Second",
    "Consumption Steps/Second",
    "Overall Steps/Second",
    "",
    "Collection Time",
    "-Inference Time",
    "-Env Step Time",
    "Consumption Time",
    "-GAE Time",
    "-PPO Learn Time",
    "",
    "Collected Timesteps",
    "Total Timesteps",
    "Total Iterations",
    "Opponent Version",
]


class Learner:
    def __init__(self, makeEnv, cfg, stepCallback=None):
        self.cfg = cfg
        self.stepCallback = stepCallback

        if cfg.renderMode:
            cfg.numGames = 1
            cfg.sendMetrics = cfg.addRewardsToMetrics = False
            cfg.savePolicyVersions = cfg.skillTracker.enabled = False

        sim.init(cfg.collisionMeshesPath, silent=True)

        print("Learner::Learner():")
        if cfg.randomSeed == -1:
            cfg.randomSeed = int(time.time() * 1000) % 2**31
        torch.manual_seed(cfg.randomSeed)
        self.rng = np.random.default_rng(cfg.randomSeed)
        print(f'\tCheckpoint Save/Load Dir: "{cfg.checkpointFolder}"')

        if cfg.device == "auto":
            cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(cfg.device)
        print("\tUsing CUDA GPU device..." if self.device.type == "cuda" else "\tUsing CPU device...")

        print("\tCreating envs...")
        self.envSet = sim.EnvSet(
            [makeEnv(i) for i in range(cfg.numGames)], cfg.tickSkip, cfg.actionDelay, cfg.addRewardsToMetrics,
            vizRewards=cfg.renderMode or cfg.vizRewards)
        self.rewardScheduler = RewardScheduler(cfg.rewardSchedules, self.envSet) if cfg.rewardSchedules else None

        print("\tMaking PPO learner...")
        self.ppo = PPO(
            self.envSet.obsSize, self.envSet.numActions, cfg.ppo, self.device, self.envSet.obsQuerySize, self.envSet.obsTokenSize)
        assert cfg.ppo.batchSize <= cfg.ppo.timestepsPerIteration, "batchSize can't be bigger than timestepsPerIteration"

        self.returnStat = WelfordStat() if cfg.standardizeReturns else None
        self.totalTimesteps = 0
        self.totalIterations = 0
        self.runId = ""

        if cfg.skillTracker.enabled or cfg.pastOpponentChance > 0:
            cfg.savePolicyVersions = True
        self.versions = None
        if cfg.savePolicyVersions:
            assert cfg.checkpointFolder, "Policy versions need a checkpoint folder"
            self.versions = PolicyVersions(self, makeEnv)

        # Created before load() so a saved controller state can restore the scale
        self.entropyController = None
        if cfg.entropyController.enabled:
            self.entropyController = EntropyController(cfg.entropyController, cfg.ppo)

        # Same deal: restores the saved factor after load()
        self.klController = None
        if cfg.klController.enabled:
            self.klController = KLController(cfg.klController)

        if cfg.checkpointFolder:
            self.load()
            if self.versions:
                self.versions.load(self.totalTimesteps)

        # Weight-only warm start; a resumed checkpoint takes precedence, and it must
        # happen before makeActor() so any CUDA graph captures the transferred weights
        if cfg.transferFrom:
            if self.totalTimesteps > 0:
                print("Learner: resumed a checkpoint, ignoring transferFrom")
            else:
                path = cfg.transferFrom
                if not os.path.isabs(path):
                    path = os.path.join(projectFolder, path)
                print(f"Learner: transferring weights from \"{path}\"")
                transferLoad(self.ppo, path)
                print(" > Weights only: optimizer, schedules and step counters are fresh")

        # Right after load(), so render mode and the first collection both see the
        # weights matching the current step count
        if self.rewardScheduler:
            self.rewardScheduler.apply(self.totalTimesteps)

        self.metrics = None
        if cfg.sendMetrics:
            print("Initializing MetricSender...")
            self.metrics = Wandb(cfg.metricsProjectName, cfg.metricsGroupName, cfg.metricsRunName, self.runId)
            print(f' > {"Continuing" if self.runId else "Starting"} run with ID : "{self.metrics.runId}"...')
            self.runId = self.metrics.runId
            print(" > MetricSender initalized.")
        print("=" * 40)

        # Steps of episodes that haven't finished yet carry over to the next iteration
        numPlayers = self.envSet.numPlayers
        starts = self.envSet.arenaPlayerStartIdx
        self.playerGame = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, numPlayers)))
        self.steps = {key: [] for key in ("obs", "masks", "actions", "logProbs", "rewards", "terminals")}
        self.stepBase = 0  # Absolute index of steps[...][0]
        self.epStart = np.zeros(numPlayers, np.int64)  # Where each player's current episode starts in steps
        self.epLen = np.zeros(numPlayers, np.int64)
        self.truncNextObs = {}  # (absolute step, player): obs after the truncated step
        self.maxEpisodeLength = int(cfg.ppo.maxEpisodeDuration * (120 / cfg.tickSkip))
        # All arenas reset at construction, and episode lengths are near-constant
        # (e.g. every NoTouch truncation fires on the exact same step), so whole
        # waves of arenas terminate together forever. collect() can only exit when
        # completed crosses its target, and it only crosses inside a wave, so every
        # iteration collects a full wave of extra steps (measured 2.15x the target).
        # Truncating each game's first episode at a random step spreads the episode
        # phases permanently; the normal truncation machinery bootstraps those cuts,
        # and each game's arena re-randomizes on the next reset().
        # Keyed by global step number, because the phases outlive the first iteration.
        self.staggerSchedule = {}
        if cfg.staggerFirstEpisodes:
            for game, phase in enumerate(self.rng.integers(1, self.maxEpisodeLength + 1, len(starts))):
                self.staggerSchedule.setdefault(int(phase), []).append(game)
        else:
            self.staggerSchedule = None
        self.staggerStep = 0
        self.renderSave = None
        self.actor = self.ppo.makeActor(numPlayers, self.envSet.obsSize, self.envSet.numActions)

        # False for players driven by a past policy version; their steps aren't trained on
        self.trainMask = np.ones(numPlayers, bool)
        self.opponents = None
        if cfg.pastOpponentChance > 0:
            self.opponents = PastOpponentManager(self)
            self.trainMask[self.opponents.playerIdx] = False

        # Uploads for learn() run here while the value pass computes on the main stream
        self.copyStream = torch.cuda.Stream() if self.device.type == "cuda" else None

    def collect(self, report):
        cfg, envSet, steps = self.cfg, self.envSet, self.steps
        inferTime = envTime = 0
        completed = numSteps = 0

        while completed < cfg.ppo.timestepsPerIteration:
            t = time.perf_counter()
            envSet.reset()
            envTime += time.perf_counter() - t

            obs = envSet.obs.copy()
            masks = envSet.actionMasks.copy()
            if not np.isfinite(obs).all():
                raise RuntimeError("Obs builder produced a NaN/inf value")

            envSet.stepFirstHalf()

            t = time.perf_counter()
            actions, logProbs = self.actor(obs, masks)
            if self.opponents is not None and self.opponents.actor is not None:
                # Orange players in past-opponent games act with the frozen version
                oppIdx = self.opponents.playerIdx
                oppActions, oppLogProbs = self.opponents.actor(obs[oppIdx], masks[oppIdx])
                actions[oppIdx] = oppActions
                logProbs[oppIdx] = oppLogProbs
            inferTime += time.perf_counter() - t

            t = time.perf_counter()
            envSet.stepSecondHalf(actions)
            envTime += time.perf_counter() - t

            # Truncate first episodes at their staggered phases (writes through the
            # C++ view, so reset() re-randomizes the arena on the next loop pass)
            if self.staggerSchedule is not None:
                self.staggerStep += 1
                for game in self.staggerSchedule.pop(self.staggerStep, ()):
                    if envSet.terminals[game] == 0:
                        envSet.terminals[game] = 2
                if not self.staggerSchedule:
                    self.staggerSchedule = None

            if self.stepCallback and random.random() <= 0.25:
                self.stepCallback(envSet, report)
            if cfg.addRewardsToMetrics and self.rng.integers(cfg.rewardSampleRandInterval) == 0:
                self.addRewardMetrics(report)

            terminals = envSet.terminals[self.playerGame].astype(np.int8)
            self.epLen += 1
            terminals[(terminals == 0) & (self.epLen >= self.maxEpisodeLength)] = 2  # Too long, truncate (no reset)

            absStep = self.stepBase + len(steps["obs"])
            for p in np.flatnonzero((terminals == 2) & self.trainMask):
                self.truncNextObs[(absStep, p)] = envSet.obs[p].copy()

            ended = terminals != 0
            # Only trainable players' steps count toward the iteration (the rest get dropped)
            completed += self.epLen[ended & self.trainMask].sum()
            self.epLen[ended] = 0

            steps["obs"].append(obs)
            steps["masks"].append(masks)
            steps["actions"].append(actions)
            steps["logProbs"].append(logProbs)
            steps["rewards"].append(envSet.rewards.copy())
            steps["terminals"].append(terminals)
            numSteps += 1

        report["Inference Time"] = inferTime
        report["Env Step Time"] = envTime
        return numSteps * int(self.trainMask.sum())

    def addRewardMetrics(self, report):
        lastRewards = self.envSet.getLastRewards()
        games = self.rng.integers(len(lastRewards), size=min(len(lastRewards), self.cfg.maxRewardSamples))
        for name, val in zip(self.envSet.rewardNames, lastRewards[games].mean(0)):
            report.addAvg("Rewards/" + name, val)

    def takeEpisodes(self):
        steps = self.steps
        terminals = np.stack(steps["terminals"])
        numSteps, numPlayers = terminals.shape

        hasTerm = terminals != 0
        lastTerm = numSteps - 1 - np.argmax(hasTerm[::-1], axis=0)
        lastTerm[~hasTerm.any(0)] = -1
        # Past-opponent players (trainMask False) don't get gathered
        counts = np.where((lastTerm >= self.epStart) & self.trainMask, lastTerm - self.epStart + 1, 0)

        playerIdx = np.repeat(np.arange(numPlayers), counts)
        offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        stepIdx = np.repeat(self.epStart, counts) + offsets

        # Gather step by step, stacking every stored step gets slow once long episodes carry over
        order = np.argsort(stepIdx, kind="stable")
        bounds = np.searchsorted(stepIdx[order], np.arange(numSteps + 1))
        exp = {}
        for key, vals in steps.items():
            out = np.empty((len(stepIdx),) + vals[0].shape[1:], vals[0].dtype)
            for t in np.flatnonzero(np.diff(bounds)):
                rows = order[bounds[t]:bounds[t + 1]]
                out[rows] = vals[t][playerIdx[rows]]
            exp[key] = out
        truncRows = np.flatnonzero(exp["terminals"] == 2)
        exp["truncNextObs"] = np.array(
            [self.truncNextObs.pop((self.stepBase + stepIdx[r], playerIdx[r])) for r in truncRows], np.float32
        ).reshape(len(truncRows), self.envSet.obsSize)
        exp["truncRows"] = truncRows

        # Masked players don't get gathered, but their bookkeeping still advances, or
        # their stuck epStart would pin cut at 0 and nothing would ever be freed
        newStart = np.where(lastTerm >= self.epStart, lastTerm + 1, self.epStart)
        cut = newStart.min()
        for vals in steps.values():
            del vals[:cut]
        self.epStart = newStart - cut
        self.stepBase += cut
        return exp

    def iteration(self):
        cfg = self.cfg
        report = Report()

        # Before collect/learn, so this iteration trains at the LR matching totalTimesteps
        self.ppo.applyLRDecay(self.totalTimesteps, report,
                              self.klController.factor if self.klController else 1)
        if self.rewardScheduler:
            self.rewardScheduler.apply(self.totalTimesteps, report)

        collectStart = time.perf_counter()
        stepsCollected = self.collect(report)
        exp = self.takeEpisodes()
        collectionTime = time.perf_counter() - collectStart

        consumeStart = time.perf_counter()
        dev = self.device
        tObs = torch.from_numpy(exp["obs"]).to(dev)
        valuesGPU = self.ppo.valuesBatched(tObs)  # Queued on the main stream, runs while we upload below

        # Upload the learn inputs that don't depend on the values (GAE's advantages do)
        # on a side stream, so the copies overlap the value pass instead of running after it
        copyStream = self.copyStream
        if copyStream is not None:
            with torch.cuda.stream(copyStream):
                tMasks = torch.from_numpy(exp["masks"]).to(dev).bool()
                tActions = torch.from_numpy(exp["actions"]).to(dev).long()
                tLogProbs = torch.from_numpy(exp["logProbs"]).to(dev)
                tTruncObs = torch.from_numpy(exp["truncNextObs"]).to(dev)

            # Everything below (truncated value pass, learn) runs on the main stream,
            # so order it after the uploads and mark the tensors for the allocator
            mainStream = torch.cuda.current_stream()
            mainStream.wait_stream(copyStream)
            for tensor in (tMasks, tActions, tLogProbs, tTruncObs):
                tensor.record_stream(mainStream)
        else:
            tMasks = torch.from_numpy(exp["masks"]).to(dev).bool()
            tActions = torch.from_numpy(exp["actions"]).to(dev).long()
            tLogProbs = torch.from_numpy(exp["logProbs"]).to(dev)
            tTruncObs = torch.from_numpy(exp["truncNextObs"]).to(dev)

        values = valuesGPU.cpu().numpy()  # Waits for the value pass
        truncValues = np.zeros_like(values)
        truncValues[exp["truncRows"]] = self.ppo.valuesBatched(tTruncObs).cpu().numpy()

        t = time.perf_counter()
        returnStd = self.returnStat.std() if self.returnStat else 1
        advantages, returns, clipPortion = sim.gae(
            exp["rewards"], exp["terminals"], values, truncValues,
            cfg.ppo.gaeGamma, cfg.ppo.gaeLambda, returnStd, cfg.ppo.rewardClipRange
        )
        report["GAE Time"] = time.perf_counter() - t
        report["Clipped Reward Portion"] = clipPortion

        if self.returnStat:
            report["GAE/Returns STD"] = returnStd
            self.returnStat.increment(returns[self.rng.integers(len(returns), size=min(cfg.maxReturnSamples, len(returns)))])
        report["GAE/Avg Return"] = np.abs(returns).mean()
        report["GAE/Avg Advantage"] = np.abs(advantages).mean()
        targetValues = values + advantages
        report["GAE/Avg Val Target"] = np.abs(targetValues).mean()
        report["Explained Variance"] = 1 - np.var(targetValues - values) / max(np.var(targetValues), 1e-8)
        report["Average Step Reward"] = exp["rewards"].mean()
        report["Episode Length"] = len(exp["terminals"]) / max((exp["terminals"] != 0).sum(), 1)

        t = time.perf_counter()
        self.ppo.learn({
            "obs": tObs,
            "masks": tMasks,
            "actions": tActions,
            "logProbs": tLogProbs,
            "advantages": torch.from_numpy(advantages).to(dev),
            "targetValues": torch.from_numpy(targetValues).to(dev),
        }, report)
        report["PPO Learn Time"] = time.perf_counter() - t
        consumptionTime = time.perf_counter() - consumeStart

        report["Collection Time"] = collectionTime
        report["Consumption Time"] = consumptionTime
        report["Collection Steps/Second"] = stepsCollected / collectionTime
        report["Consumption Steps/Second"] = stepsCollected / consumptionTime
        report["Overall Steps/Second"] = stepsCollected / (collectionTime + consumptionTime)

        prevTimesteps = self.totalTimesteps
        self.totalTimesteps += stepsCollected
        self.totalIterations += 1
        report["Collected Timesteps"] = stepsCollected
        report["Total Timesteps"] = self.totalTimesteps
        report["Total Iterations"] = self.totalIterations

        if self.versions:
            self.versions.onIteration(report, self.totalTimesteps, prevTimesteps)
        if self.opponents:
            self.opponents.refresh(report)
        if self.klController:
            self.klController.onIteration(report)
        if self.entropyController:
            self.entropyController.onIteration(report, self.totalTimesteps)
        return report, prevTimesteps

    def start(self, stepCallback=None):
        self.stepCallback = stepCallback or self.stepCallback
        cfg = self.cfg
        print("Learner::Start():")
        print(f"\tObs size: {self.envSet.obsSize}")
        print(f"\tAction amount: {self.envSet.numActions}")
        if cfg.renderMode:
            print("\t(Render mode enabled)")
            return self.render()
        print("Press 'Q' to save and quit!")

        while True:
            report, prevTimesteps = self.iteration()

            quit = False
            while msvcrt.kbhit():
                if msvcrt.getwch().upper() == "Q":
                    quit = True

            report.finish()
            if self.metrics:
                self.metrics.send(report)
            report.display(displayRows)

            if cfg.checkpointFolder and (quit or self.totalTimesteps // cfg.tsPerSave > prevTimesteps // cfg.tsPerSave):
                self.save()

            if quit:
                if self.metrics:
                    self.metrics.finish()
                return

    # Plays the newest save from any build folder in RocketSimVis, start RocketSimVis first
    def render(self):
        cfg = self.cfg
        print("Press 'Q' to quit!")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        stepTime = cfg.tickSkip / 120 / cfg.renderTimeScale
        nextStep = time.perf_counter()
        checkSave = True
        episodeStep = 0

        # Player labels for the reward panel, teams don't change mid-run
        team = self.envSet.getStats()["team"]
        counts = [0, 0]
        playerLabels = []
        for t in team:
            counts[t] += 1
            playerLabels.append(("Blue " if t == 0 else "Orange ") + str(counts[t] - 1))

        while True:
            # On start and after each goal or reset
            if checkSave:
                saves = glob.glob(os.path.join(projectFolder, "out", "build", "*", "checkpoints", "*", "models.pt"))
                try:
                    newest = os.path.dirname(max(saves, key=os.path.getmtime)) if saves else None
                except FileNotFoundError:
                    newest = None  # Training deleted an old save mid-check, looks again next reset
                if newest:
                    if newest != self.renderSave:
                        self.renderSave = newest
                        cfg.checkpointFolder = os.path.dirname(newest)
                        with contextlib.redirect_stdout(None):
                            self.load()
                        print(f"\rWatching: {self.totalTimesteps:,} steps", end="", flush=True)

            self.envSet.reset()
            obs, masks = self.envSet.obs.copy(), self.envSet.actionMasks.copy()
            self.envSet.stepFirstHalf()
            actions, _ = self.actor(obs, masks)
            self.envSet.stepSecondHalf(actions)
            checkSave = self.envSet.terminals[0] != 0

            packet = self.envSet.getRenderState(0)
            # Reward panel data: raw values from the last step + ground-truth totals.
            # Omitted entirely when the env has no rewards (an empty block would make
            # RocketSimVis auto-open the panel and index into an empty values list)
            viz = self.envSet.getRewardViz(0)
            if len(viz["names"]):
                packet["rewards"] = {
                    "names": list(viz["names"]),
                    "weights": [float(w) for w in viz["weights"]],
                    "zeroSum": list(viz["zeroSum"]),  # True where the reward is zero-sum mixed
                    "values": viz["values"].tolist(),  # [reward][player], the reward's own output
                    "valuesMixed": viz["valuesMixed"].tolist(),  # Same but with zero-sum mixing applied
                    "debug": viz["debug"],  # [reward] -> list of [name, value] pairs
                    "totals": self.envSet.rewards[:len(playerLabels)].tolist(),
                    "step": episodeStep,
                    "terminal": bool(checkSave),
                    "players": playerLabels,
                }
            sock.sendto(json.dumps(packet).encode(), renderAddress)

            while msvcrt.kbhit():
                if msvcrt.getwch().upper() == "Q":
                    return

            episodeStep = 0 if checkSave else episodeStep + 1
            nextStep += stepTime
            time.sleep(max(0, nextStep - time.perf_counter()))

    def checkpointDirs(self):
        if not os.path.isdir(self.cfg.checkpointFolder):
            return []
        folder = self.cfg.checkpointFolder
        # Saves still being written have no models.pt yet
        return sorted(int(name) for name in os.listdir(folder) if name.isdigit() and os.path.exists(os.path.join(folder, name, "models.pt")))

    def save(self):
        folder = os.path.join(self.cfg.checkpointFolder, str(self.totalTimesteps))
        print(f'Saving to folder "{folder}"...')
        os.makedirs(folder, exist_ok=True)
        stats = {
            "totalTimesteps": self.totalTimesteps, "totalIterations": self.totalIterations, "runId": self.runId,
            "tickSkip": self.cfg.tickSkip, "actionDelay": self.cfg.actionDelay,
        }
        if self.returnStat:
            stats["returnStat"] = vars(self.returnStat)
        if self.versions:
            stats["skillRatings"] = self.versions.curRatings
            self.versions.save()
        if self.entropyController:
            stats["entropyController"] = self.entropyController.state()
        if self.klController:
            stats["klController"] = self.klController.state()
        with open(os.path.join(folder, "stats.json"), "w") as f:
            json.dump(stats, f, indent=4)
        # Written last and renamed into place, so render mode never reads half a file
        torch.save(self.ppo.state(), os.path.join(folder, "models.pt.tmp"))
        os.replace(os.path.join(folder, "models.pt.tmp"), os.path.join(folder, "models.pt"))

        saved = self.checkpointDirs()
        if self.cfg.checkpointsToKeep != -1:
            for ts in saved[:-self.cfg.checkpointsToKeep]:
                shutil.rmtree(os.path.join(self.cfg.checkpointFolder, str(ts)))
        print(" > Done.")

    def load(self):
        print(f'Loading most recent checkpoint in "{self.cfg.checkpointFolder}"...')
        saved = self.checkpointDirs()
        if not saved:
            if not self.cfg.renderMode:
                print(" > No checkpoints found, starting new model.")
            return
        folder = os.path.join(self.cfg.checkpointFolder, str(saved[-1]))
        print(f' > Loading checkpoint "{folder}"...')
        self.ppo.loadState(torch.load(os.path.join(folder, "models.pt"), map_location=self.device))
        with open(os.path.join(folder, "stats.json")) as f:
            stats = json.load(f)
        self.totalTimesteps = stats["totalTimesteps"]
        self.totalIterations = stats["totalIterations"]
        self.runId = stats["runId"]
        if self.returnStat and "returnStat" in stats:
            vars(self.returnStat).update(stats["returnStat"])
        if self.versions and "skillRatings" in stats:
            self.versions.curRatings = stats["skillRatings"]
        if self.entropyController and "entropyController" in stats:
            self.entropyController.loadState(stats["entropyController"])
        if self.klController and "klController" in stats:
            self.klController.loadState(stats["klController"])
        print(" > Done.")
