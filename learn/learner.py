import contextlib
import faulthandler
import glob
import json
import math
import os
import pickle
import queue
import shutil
import socket
import sys
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from types import SimpleNamespace

try:
	import msvcrt  # 'Q' to quit, Windows consoles only
except ImportError:
	msvcrt = None  # Linux (modal_app.py): quitting goes through Learner.quitEvent

import numpy as np
import torch

import sim
from .backup import Backups, pruneAutoBackups
from .earlystop import EarlyStopConfig, EarlyStopper
from .entropy import EntropyController, EntropyControllerConfig
from .exploiter import ExploiterConfig, ExploiterPhase
from .kl import KLController, KLControllerConfig
from .metrics import Report, Wandb
from .opponents import PFSPConfig, PastOpponentManager, StaticPolicy
from .ppo import GRAPH_CAPTURE_LOCK, PPO, GraphedActor, PPOConfig, PhaseTimer, makeActorFor, policyProbs
from .rewardschedule import RewardAutoTuner, RewardScheduler
from .distill import (TRANSFER_PULL_FREE_WEIGHT, TeacherPull, loadTeacher, makeObsAdapter,
                      runDistillation, transferPullWeightAt)
from .versions import PolicyVersions, SkillTrackerConfig


projectFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
renderAddress = ("127.0.0.1", 9273)  # RocketSimVis's default port

# Overlap-mode teardown: warn this often while waiting for the collector thread,
# give up after this long (it's a daemon, the process can exit without it).
# Module-level constants so tests can shrink them and exercise the give-up path
_OVERLAP_JOIN_WARN_S = 10
_OVERLAP_JOIN_GIVEUP_S = 60
_EMERGENCY_SAVE_TIMEOUT_S = 30


# stats.json moves between computers (modal_app.py push/pull), so a teacher inside
# the project is saved relative to it
def savedTeacherPath(path):
    full = os.path.abspath(path)
    if full.startswith(projectFolder + os.sep):
        return os.path.relpath(full, projectFolder).replace(os.sep, "/")
    return path


# Older saves hold the other computer's absolute path: take cfg.transferFrom when
# the saved path ends in it, never a different teacher
def findTeacherPath(saved, transferFrom):
    path = os.path.join(projectFolder, saved)  # An absolute saved path stays as it is
    wanted = transferFrom.replace("\\", "/")
    if not os.path.exists(path) and wanted and saved.replace("\\", "/").endswith("/" + wanted):
        return os.path.join(projectFolder, wanted)
    return path


# Stages a numpy array on the device through pinned memory when one exists (CUDA):
# pageable .to(dev) blocks the learner thread, pinned copies run asynchronously.
# pin_memory() needs a CUDA backend, so on CPU it's skipped - a plain .to() there
# is already just a memcpy
def pinUpload(arr, dev):
    t = torch.from_numpy(arr)
    return (t.pin_memory() if dev.type == "cuda" else t).to(dev, non_blocking=True)


# Joins a stuck thread loudly instead of hanging teardown forever. Returns True if
# the thread exited, False if it was abandoned
def joinThreadLoud(thread, name):
	waited = 0
	while thread.is_alive() and waited < _OVERLAP_JOIN_GIVEUP_S:
		thread.join(timeout=_OVERLAP_JOIN_WARN_S)
		if not thread.is_alive():
			break
		waited += _OVERLAP_JOIN_WARN_S
		if waited < _OVERLAP_JOIN_GIVEUP_S:
			print(f"Learner: {name} thread still running after {waited}s, waiting...")
	if thread.is_alive():
		print(f"Learner: {name} thread did not exit within {_OVERLAP_JOIN_GIVEUP_S}s, giving up "
			  "(daemon thread, its output may interleave with shutdown)")
		return False
	return True


@dataclass
class LearnerConfig:
    numGames: int = 300

    # RocketSim's broadphase mode: "light", "balanced" or "heavy". Same simulation
    # results; light was the fastest measured in 1v1 (not measured with more cars)
    arenaMemMode: str = "light"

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

    # Backups (see backup.py): the checkpoint with its policy versions and exploiters,
    # all of these settings, the rewards, and main.py. Press 'B' to make one, or set
    # tsPerBackup > 0 for automatic ones. Relative paths work like checkpointFolder's.
    # backupsToKeep limits the automatic ones only (0 keeps all)
    backupFolder: str = "backups"
    tsPerBackup: int = 0
    backupsToKeep: int = 5

    # Windows only: opt the process out of background power throttling (EcoQoS), which
    # otherwise slows env stepping a lot while the window is minimized or unfocused.
    # Costs power and heat, and competes harder with whatever else is running
    disablePowerThrottling: bool = True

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
    # Once the pool holds maxOldVersions, drop the version the live agent beats most
    # (highest tracked past-opponent win rate, over at least evictMinGames games)
    # instead of the oldest. Falls back to the oldest while nothing is measured enough
    evictBeatenVersions: bool = False
    evictMinGames: int = 20

    # Bradley-Terry Elo ratings from games against old versions (turns on savePolicyVersions)
    skillTracker: SkillTrackerConfig = field(default_factory=SkillTrackerConfig)

    # Fraction of games where the orange side plays a random saved policy version
    # instead of the live policy (turns on savePolicyVersions). Those players' steps
    # aren't trained on, so trained steps per iteration drop by about half this fraction
    pastOpponentChance: float = 0

    # Prioritized fictitious self-play for the past opponents above: samples versions
    # weighted by a priority from the agent's tracked win rate against them instead of
    # uniformly at random - competitive versions dominate the rotation, dominated ones
    # fade out
    pfsp: PFSPConfig = field(default_factory=PFSPConfig)

    # Previously trained models to also play against, alongside the saved versions
    # of this run (paths to a models.pt or its checkpoint folder, relative paths
    # resolve from the project folder). They join the same PFSP pool - sampled by
    # tracked win rate like any past version, with pfsp.externalFloor to keep them
    # from fading out once beaten. Each keeps its own architecture and obs size: a
    # 1v1 model in a bigger env plays through an obs projection (each player
    # independently sees itself + the opponent nearest the ball, no teammate
    # awareness, so win rates against it aren't comparable with full-team
    # opponents). Point at frozen checkpoints - a models.pt an active run is still
    # writing changes its identity (and tracked stats) on every save. Needs
    # pastOpponentChance > 0; with externals configured, the opponent pool is
    # non-empty from the first iteration of a fresh run
    externalOpponents: list = field(default_factory=list)
    # A folder with GalactusV2's SHARED_HEAD.lt and POLICY.lt can be listed above too
    # (see galactus.py). True plays its most likely action, like its RLBot build does
    galactusDeterministic: bool = True

    # AlphaStar-style main exploiter phases (see ExploiterConfig): every
    # exploiter.everySteps, main training pauses while the live model, starting
    # from the main weights, trains to beat a frozen copy of the main agent; a
    # strong enough result is published to <checkpointFolder>/exploiters/ and
    # joins the past-opponent pool (pfsp.exploiterFloor), then the main state is
    # restored exactly. Needs pastOpponentChance > 0
    exploiter: ExploiterConfig = field(default_factory=ExploiterConfig)

    # Truncates every game's first episode at a random step when a fresh EnvSet is
    # made, spreading episode phases (all arenas start synchronized and near-constant
    # episode lengths keep whole waves of them terminating on the same step forever,
    # which makes collect() overshoot timestepsPerIteration by up to a full wave)
    staggerFirstEpisodes: bool = True

    # Collects the next batch on a second thread with a frozen snapshot of the
    # policy while the current batch learns: collection (CPU) and learning (GPU)
    # overlap instead of alternating. Each batch is collected with the weights from
    # (at most) one update earlier. learn() uses the same PPO objective as the
    # sequential loop (clip against the behaviour log probs), which absorbs that lag
    # like any other stale data; "Mean KL Divergence" shows the staleness. "Timing/Learner Idle" /
    # "Timing/Collector Idle" show which side is the bottleneck. Smaller
    # ppo.miniBatchSize (e.g. 25k) lets the collector's inference interleave with
    # learning better. CUDA only; off falls back to the sequential loop
    overlapCollectAndLearn: bool = True

    # Debug: every N collect passes, re-derive the stored behaviour log probs of a
    # few trainable players eagerly from the weights that acted (and, in overlap
    # mode, check every snapshot publish landed). Raises on a mismatch; reports
    # "Debug/Behaviour LogProb Err". 0 = off
    checkBehaviourLogProbs: int = 0

    # Queue the main actor's and every past-opponent actor's CUDA graph replay back
    # to back and sync the GPU once per pass, instead of a full round trip per actor
    # (with 4 opponents that was 5 syncs per pass, each waiting behind learner work)
    batchActorSync: bool = True

    # Watchdog: if no iteration finishes for this many seconds, every thread's
    # Python stack is printed to stderr (repeating at the same interval), so a hang
    # shows where each thread is stuck instead of a silent freeze. Training keeps
    # going if it was only slow. 0 disables
    hangDumpSeconds: float = 600

    # Reward weight schedules: {rewardName: (startWeight, endWeight, endSteps)},
    # linear over totalTimesteps, held at endWeight afterwards. Names come from the
    # reward classes (ZeroSumReward passes through to the wrapped reward) and unknown
    # names are a startup error. Empty = weights stay whatever makeEnv set
    rewardSchedules: dict = field(default_factory=dict)

    # Auto-tuned reward weights {rewardName: (budget, minWeight, maxWeight)}, see
    # RewardAutoTuner. Starts from the makeEnv weight, saved in the checkpoint.
    # Needs addRewardsToMetrics
    rewardAutoTune: dict = field(default_factory=dict)

    # Adapts ppo.entropyScale each iteration to track a scheduled entropy target
    entropyController: EntropyControllerConfig = field(default_factory=EntropyControllerConfig)

    # Adapts the LR each iteration to hold Mean KL Divergence at klTarget,
    # as a bounded multiplier on top of the decay-scheduled LR
    klController: KLControllerConfig = field(default_factory=KLControllerConfig)

    # Saves and quits once the skill-tracker Elo stops improving (see EarlyStopConfig)
    earlyStop: EarlyStopConfig = field(default_factory=EarlyStopConfig)

    # Transfer learning: transferFrom points at a previous run's model (path to a
    # models.pt or its checkpoint folder, relative paths resolve from the project
    # folder). It's loaded as a frozen teacher and the fresh model is pre-trained by
    # distillation to reproduce the teacher's outputs (action distribution + critic
    # value) on situations from teacher self-play, so the architectures may differ
    # (resized layers, MLP <-> attention). Ignored when resuming a checkpoint
    transferFrom: str = ""

    # Distillation budget and phase size: the budget splits into phases of
    # transferDistillPhaseSteps collected steps each (independent of
    # timestepsPerIteration, so multiple phases always happen), learned for
    # transferDistillEpochs supervised epochs at transferDistillLR. The configured
    # policy/critic LRs resume afterwards
    transferDistillSteps: int = 3_000_000
    transferDistillPhaseSteps: int = 500_000
    transferDistillEpochs: int = 2
    transferDistillLR: float = 3e-4

    # Weight of the critic-value match (MSE) against the action-distribution match
    transferDistillValueWeight: float = 1

    # The last portion of phases is collected with the student acting while the
    # teacher still labels every state (DAgger-style: covers states the student
    # visits but the teacher never did). 0 = pure teacher self-play
    transferDistillStudentActPortion: float = 0.25

    # Early stop once the student-acting stage began: quits when the epoch-0 argmax
    # match holds >= minMatch for `patience` consecutive phases, or the epoch-0
    # action loss plateaus (<= 1% relative change) for that long
    transferDistillMinMatch: float = 0.98
    transferDistillPatience: int = 2

    # After distilling, plays the student against the teacher (side-balanced) and
    # reports the goal score - a sanity check that the transfer actually landed
    transferDistillEval: bool = True

    # Teacher pull: after the distillation phase, learn() keeps adding a
    # KL-toward-teacher term to every minibatch, so early PPO updates can't tear
    # down the distilled behavior before real rewards confirm it. The weight fades
    # linearly from transferPullWeight to transferPullEndWeight over
    # transferPullSteps of RL timesteps (anchored where RL starts, restored on
    # resume), held at the end weight afterwards. The teacher is freed once the
    # weight drops below 1e-2 with a zero end weight - with a NONZERO end weight
    # it stays resident forever, which is the configured behavior, not a leak
    transferPullWeight: float = 1
    transferPullEndWeight: float = 0
    transferPullSteps: int = 7_000_000_000

    # Critic pull toward the teacher's values. Off by default: the teacher's
    # critic predicts on its own return scale, which fights the student's fresh
    # return normalizer during RL
    transferPullValueWeight: float = 0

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
    "Post-Update KL",
    "-KL Smoothed",
    "-LR Brake",
    "Teacher Pull Loss",
    "-Teacher Pull Weight",
    "SB3 Clip Fraction",
    "Explained Variance",
    "GAE Gamma",
    "Policy LR",
    "",
    "Overall Steps/Second",
    "-Collection Steps/Second",
    "-Consumption Steps/Second",
    "",
    "Total Timesteps",
    "Total Iterations",
    "Opponent Versions",
    "Opponent Win Rate",
    "Opponent Exploiter Games",
    "Steps Until Exploiter",
    "Exploiter/Phase",
    "-Exploiter/Timesteps",
    "-Exploiter/Steps Until Timeout",
    "-Exploiter/Win Rate",
    "-Exploiter/Decisive Fraction",
    "-Exploiter/Games",
    "EarlyStop/Steps Since Best",
    "-EarlyStop/2v2 Best",
    "-EarlyStop/2v2 Gain",
]


# See LearnerConfig.disablePowerThrottling. Process-wide, no system setting changes
def disableWindowsPowerThrottling():
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    # ControlMask EXECUTION_SPEED (1) with StateMask 0: never throttle execution speed
    state = PowerThrottlingState(1, 1, 0)
    processPowerThrottling = 4
    if kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), processPowerThrottling,
                                      ctypes.byref(state), ctypes.sizeof(state)):
        print("\tWindows power throttling disabled for this process")
    else:
        print(f"\tWARNING: couldn't disable Windows power throttling (error {ctypes.get_last_error()})")


class Learner:
    def __init__(self, makeEnv, cfg, stepCallback=None):
        self.cfg = cfg
        self.stepCallback = stepCallback
        # Set from any thread to save and quit after the current iteration, same as 'Q'
        self.quitEvent = threading.Event()
        # Same for 'B': back up after the current iteration
        self.backupEvent = threading.Event()

        if cfg.renderMode:
            cfg.numGames = 1
            cfg.sendMetrics = cfg.addRewardsToMetrics = False
            cfg.savePolicyVersions = cfg.skillTracker.enabled = False
            # The single game is the rendered one, so it stays self-play. Without
            # this the past-opponent manager would deploy onto 0 games (a 0-player
            # actor), and externals would trip their pastOpponentChance guard below
            cfg.pastOpponentChance = 0
            cfg.externalOpponents = []
            cfg.earlyStop.enabled = False
            cfg.exploiter.enabled = False

        sim.init(cfg.collisionMeshesPath, silent=True)
        sim.setMemWeightMode(cfg.arenaMemMode)  # Before any arena is made

        print("Learner::Learner():")
        if cfg.disablePowerThrottling:
            disableWindowsPowerThrottling()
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
        envs = [makeEnv(i) for i in range(cfg.numGames)]
        self.envSet = sim.EnvSet(
            envs, cfg.tickSkip, cfg.actionDelay, cfg.addRewardsToMetrics,
            vizRewards=cfg.renderMode or cfg.vizRewards)
        self.rewardScheduler = RewardScheduler(cfg.rewardSchedules, self.envSet) if cfg.rewardSchedules else None
        self.backups = Backups(makeEnv, envs[0], self.envSet.rewardNames)
        self.rewardTuner = None
        if cfg.rewardAutoTune and not cfg.renderMode:
            assert cfg.addRewardsToMetrics, "cfg.rewardAutoTune needs cfg.addRewardsToMetrics"
            self.rewardTuner = RewardAutoTuner(cfg.rewardAutoTune, self.envSet,
                                               [weight for _, weight in envs[0].rewards], cfg.rewardSchedules)

        print("\tMaking PPO learner...")
        self.ppo = PPO(
            self.envSet.obsSize, self.envSet.numActions, cfg.ppo, self.device, self.envSet.obsQuerySize, self.envSet.obsTokenSize)
        assert cfg.ppo.batchSize <= cfg.ppo.timestepsPerIteration, "batchSize can't be bigger than timestepsPerIteration"

        if cfg.exploiter.enabled:
            if cfg.pastOpponentChance <= 0:
                raise ValueError("cfg.exploiter needs cfg.pastOpponentChance > 0: the main agent meets "
                                 "the published exploiters in the past-opponent games")
            assert cfg.checkpointFolder, "cfg.exploiter needs a checkpoint folder"
            if not cfg.pfsp.enabled:
                print("Learner: WARNING: cfg.exploiter with cfg.pfsp.enabled = False - uniform past-opponent "
                      "picks ignore pfsp.exploiterFloor, so published exploiters get no game slice")

        self.returnStat = WelfordStat() if cfg.standardizeReturns else None
        self.totalTimesteps = 0
        self.totalIterations = 0
        self.runId = ""
        self.runName = ""  # cfg.metricsRunName that runId was started under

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

        # Restored after load() and the version pool below
        self.earlyStop = None
        self.savedEarlyStop = None
        if cfg.earlyStop.enabled:
            assert cfg.skillTracker.enabled, "cfg.earlyStop needs cfg.skillTracker.enabled (it reads the Elo)"
            assert cfg.checkpointFolder, "cfg.earlyStop needs a checkpoint folder"
            self.earlyStop = EarlyStopper(cfg.earlyStop, os.path.join(cfg.checkpointFolder, "best"))

        # Teacher pull state, declared BEFORE load(): load() re-arms it from the
        # saved anchor on resume (runDistillation() arms it on fresh runs), so the
        # defaults can't clobber what it just armed
        for pullKnob in ("transferPullWeight", "transferPullEndWeight",
                         "transferPullSteps", "transferPullValueWeight"):
            if getattr(cfg, pullKnob) < 0:
                raise ValueError(f"cfg.{pullKnob} can't be negative")
        self.teacherPull = None
        self.pullAnchor = 0
        self.pullTeacherPath = ""

        # Distillation transfer (see transferFrom); a resumed checkpoint takes
        # precedence. Only the path is resolved here - the phase itself runs in
        # start(), after the training actor and its CUDA graph exist (the graph
        # reads weights in place, so it picks up the distilled weights)
        self.loadedCheckpoint = False
        if cfg.checkpointFolder:
            self.load()
            if self.versions:
                self.versions.load(self.totalTimesteps)
                # Externals join the pool after the regular versions load (render
                # mode force-disables the pool above and skips them with it)
                if cfg.externalOpponents:
                    if cfg.pastOpponentChance <= 0:
                        raise ValueError(
                            "cfg.externalOpponents needs cfg.pastOpponentChance > 0: they play "
                            "in the past-opponent games, and with none configured they'd never deploy")
                    self.versions.loadExternal([
                        p if os.path.isabs(p) else os.path.join(projectFolder, p)
                        for p in cfg.externalOpponents])
                if cfg.exploiter.enabled:
                    # Published exploiters from earlier phases, oldest first
                    exploiterFolder = os.path.join(cfg.checkpointFolder, "exploiters")
                    published = ExploiterPhase.publishedIn(exploiterFolder)
                    if published:
                        self.versions.loadExternal(published, kind="exploiter")
                        self.versions.pruneExploiters(cfg.exploiter.maxInPool, cfg.evictMinGames,
                                                      os.path.join(exploiterFolder, "retired"))
            if self.earlyStop:
                self.earlyStop.restore(self.savedEarlyStop, self.totalTimesteps)
                self.savedEarlyStop = None

        self.transferPath = ""
        if cfg.transferFrom and cfg.transferDistillSteps > 0:
            if self.loadedCheckpoint:
                print("Learner: resumed a checkpoint, ignoring transferFrom")
            else:
                self.transferPath = cfg.transferFrom
                if not os.path.isabs(self.transferPath):
                    self.transferPath = os.path.join(projectFolder, self.transferPath)

        # (Pull state itself lives above load(); this warning needs transferPath)
        if cfg.transferPullWeight > 0 and not self.transferPath and self.teacherPull is None:
            # Not an error: a resumed checkpoint may arm the pull from its saved
            # teacherPull anchor. Only fresh runs without transferFrom lose it
            print("Learner: transferPullWeight > 0 but transferFrom is unset - the pull "
                  "only arms if this checkpoint saved one")

        # Right after load(), so render mode and the first collection both see the
        # weights matching the current step count
        if self.rewardScheduler:
            self.rewardScheduler.apply(self.totalTimesteps)

        self.metrics = None
        if cfg.sendMetrics:
            print("Initializing MetricSender...")
            # A changed run name starts a new wandb run, the model itself carries on
            if self.runId and cfg.metricsRunName != self.runName:
                print(f' > Run name changed from "{self.runName}" to "{cfg.metricsRunName}"')
                self.runId = ""
            self.metrics = Wandb(cfg.metricsProjectName, cfg.metricsGroupName, cfg.metricsRunName, self.runId)
            print(f' > {"Continuing" if self.runId else "Starting"} run with ID : "{self.metrics.runId}"...')
            self.runId = self.metrics.runId
            self.runName = cfg.metricsRunName
            print(" > MetricSender initalized.")
        print("=" * 40)

        # Steps of episodes that haven't finished yet carry over to the next iteration
        numPlayers = self.envSet.numPlayers
        starts = self.envSet.arenaPlayerStartIdx
        self.playerGame = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, numPlayers)))
        self.steps = {key: [] for key in ("obs", "masks", "actions", "logProbs", "rewards", "terminals")}
        self.stepBase = 0  # Absolute index of steps[...][0]
        # Buffers of finished steps, reused by collect(): a fresh multi-MB array every step
        # costs several times more in page faults than the copy itself, far more on Linux VMs
        self.spare = {"obs": [], "masks": []}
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
        # resetAllGames() re-synchronizes every arena too, so it re-staggers the same way
        self.restagger()
        self.lastSavedTimesteps = None  # totalTimesteps of the last regular checkpoint save
        self.renderSave = None
        self.actor = self.ppo.makeActor(numPlayers, self.envSet.obsSize, self.envSet.numActions)

        # False for players driven by a past policy version; their steps aren't trained on
        self.trainMask = np.ones(numPlayers, bool)
        self.opponents = None
        if cfg.pastOpponentChance > 0:
            self.opponents = PastOpponentManager(self)
            self.trainMask[self.opponents.playerIdx] = False

        # Main exploiter phases: swaps self.opponents/self.trainMask while one runs
        self.exploiter = None
        if cfg.exploiter.enabled:
            self.exploiter = ExploiterPhase(self)
            self.exploiter.tryResume()

        # Uploads for learn() run here while the value pass computes on the main stream
        self.copyStream = torch.cuda.Stream() if self.device.type == "cuda" else None

        # The collect loop may run on its own thread (overlapCollectAndLearn), so it
        # gets its own rng - np.random.Generator isn't safe to share across threads
        self.collectRng = np.random.default_rng(cfg.randomSeed ^ 0x5EED)
        # Experience keys that get uploaded to the GPU: gathered straight into pinned
        # buffers so the H2D copies in consume() are fast and asynchronous
        self.pinExp = self.device.type == "cuda"
        # takeEpisodes() copies the wide arrays (obs, masks) in C++ on this many threads.
        # In overlap mode the whole copy runs on the one gather worker, so the collector
        # goes straight on to its next batch (see takeEpisodesAsync)
        self.gatherThreads = min(4, os.cpu_count() or 1)
        self.gatherExecutor = ThreadPoolExecutor(1, "gather")
        self.gatherFutures = []
        self.uploadKeys = ("obs", "masks", "actions", "logProbs")
        # Under fp16 autocast the first Linear rounds obs to fp16 anyway, so the
        # gathered obs are stored as fp16: same numbers, half the VRAM/upload. The
        # whole iteration's obs stay resident on the GPU for the learn pass, and on
        # Windows going over VRAM doesn't OOM, it silently spills into shared system
        # memory and runs ~10x slower - this is most of the memory at large batches
        self.obsHalf = self.pinExp and self.ppo.useFP16
        # collect() then rounds each step's obs to fp16 once, up front, and both the
        # actors and the stored steps use that. Attention models need the raw obs
        self.collectHalf = self.obsHalf and not cfg.ppo.attention
        self.allPlayers = np.arange(numPlayers, dtype=np.int64)
        self.oneStep = np.array([0, numPlayers], np.int64)
        self.overlapped = False

    def collect(self, report, actor=None, stream=None, stopEvent=None, actorLock=None, actorModels=None):
        cfg, envSet, steps = self.cfg, self.envSet, self.steps
        actor = actor if actor is not None else self.actor
        actorModels = actorModels if actorModels is not None else self.ppo.models
        checkEvery = cfg.checkBehaviourLogProbs
        batched = cfg.batchActorSync and isinstance(actor, GraphedActor)
        # Per-phase wall times (Timing/Collect ...), sent to wandb only
        tm = dict.fromkeys(("Reset", "Obs Copy", "Main Infer", "Opp Infer", "Second Half",
                            "Callbacks", "Bookkeeping", "Opp Refresh"), 0.0)
        completed = numSteps = 0
        tuneSums = 0

        while completed < cfg.ppo.timestepsPerIteration:
            if stopEvent is not None and stopEvent.is_set():
                return 0

            # A new past-opponent version needs a CUDA graph capture, which must not
            # race this thread's own replays - rebuild between passes, on this thread
            if self.opponents is not None and self.opponents.refreshDue:
                t = time.perf_counter()
                self.opponents.refreshDue = False
                # Under the collector's stream, so the new graphs take its priority
                # (they're captured on a private stream, see GraphedActor)
                with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
                    self.opponents.refresh(report)
                tm["Opp Refresh"] += time.perf_counter() - t

            t0 = time.perf_counter()
            envSet.reset()
            t1 = time.perf_counter()

            # Finiteness is checked in C++ while the obs are built (obsFinite), the
            # old np.isfinite scan over the whole obs buffer was ~0.2ms per pass
            if not envSet.obsFinite.all():
                raise RuntimeError("Obs builder produced a NaN/inf value")
            obs = self._keepObs()
            masks = self._keep("masks", envSet.actionMasks)
            t2 = time.perf_counter()
            tm["Reset"] += t1 - t0
            tm["Obs Copy"] += t2 - t1

            units = self.opponents.inferUnits if self.opponents is not None else ()
            # On the collector's own stream in overlap mode, so replays never queue
            # behind the learner's kernels on the default stream
            streamCtx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
            with streamCtx:
                # The learner thread publishes new snapshot weights onto this same
                # stream; the lock keeps its copies from interleaving with this
                # replay's launches, so a pass never runs on a half-copied weight set
                with actorLock if actorLock is not None else contextlib.nullcontext():
                    if batched:
                        # Every graphed actor's replay queued back to back, then ONE
                        # sync: a round trip per actor each waited out whatever
                        # learner kernel was running (cfg.batchActorSync)
                        actor.launch(obs, masks)
                        launched = [u for u in units if hasattr(u.actor, "launch")]
                        for u in launched:
                            u.actor.launch(obs[u.playerIdx], masks[u.playerIdx])
                        # The first half (the old actions, actionDelay ticks) runs while the
                        # GPU does. Both branches call it exactly once, EnvSet checks that
                        envSet.stepFirstHalf()
                        torch.cuda.current_stream().synchronize()
                        actions, logProbs = actor.fetch()
                    else:
                        envSet.stepFirstHalf()
                        actions, logProbs = actor(obs if isinstance(actor, GraphedActor) else envSet.obs, masks)
                        launched = ()
                    t3 = time.perf_counter()
                    # Still under the lock: no publish can land between the replay
                    # and the re-derivation, so both see the same weights
                    if checkEvery > 0 and numSteps % checkEvery == 0:
                        self._checkBehaviourLogProbs(report, actorModels, obs, masks, actions, logProbs)
                # Orange players in past-opponent games act with their group's version
                for u in units:
                    if u in launched:
                        oppActions, oppLogProbs = u.actor.fetch()
                    else:
                        unitObs = obs if isinstance(u.actor, GraphedActor) else envSet.obs
                        oppActions, oppLogProbs = u.actor(unitObs[u.playerIdx], masks[u.playerIdx])
                    if checkEvery > 0 and numSteps % checkEvery == 0:
                        self._checkOpponentLogProbs(report, u, obs, masks, oppActions, oppLogProbs)
                    actions[u.outIdx] = oppActions[u.rows]
                    logProbs[u.outIdx] = oppLogProbs[u.rows]
            t4 = time.perf_counter()
            tm["Main Infer"] += t3 - t2
            tm["Opp Infer"] += t4 - t3

            envSet.stepSecondHalf(actions)
            t5 = time.perf_counter()
            tm["Second Half"] += t5 - t4

            # Opponent win-rate data from the games that just ended: goals decide a
            # winner by ball position, truncations count as draws where the manager
            # tracks them (the exploiter phase does). Recorded BEFORE the stagger cuts
            # below, so those artificial truncations never count as draws. getStats
            # is only paid when something actually ended
            if self.opponents is not None and self.opponents.groups \
                    and np.any(envSet.terminals[self.opponents.gameIdx] != 0):
                self.opponents.recordOutcomes(envSet, report)

            # Truncate first episodes at their staggered phases (writes through the
            # C++ view, so reset() re-randomizes the arena on the next loop pass)
            if self.staggerSchedule is not None:
                self.staggerStep += 1
                for game in self.staggerSchedule.pop(self.staggerStep, ()):
                    if envSet.terminals[game] == 0:
                        envSet.terminals[game] = 2
                if not self.staggerSchedule:
                    self.staggerSchedule = None

            if self.stepCallback and self.collectRng.random() <= 0.125:  # Metrics only, sampled like the reward metrics
                self.stepCallback(envSet, report)
            if cfg.addRewardsToMetrics and self.collectRng.integers(cfg.rewardSampleRandInterval) == 0:
                self.addRewardMetrics(report)
            if self.rewardTuner:  # Every step and game: dashes are far too rare to sample
                tuneSums = tuneSums + np.asarray(self.rewardTuner.sample(envSet.getLastRewards()))
            t6 = time.perf_counter()
            tm["Callbacks"] += t6 - t5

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
            tm["Bookkeeping"] += time.perf_counter() - t6

        # Same meaning as before the per-phase split: actor calls / env calls
        report["Inference Time"] = tm["Main Infer"] + tm["Opp Infer"]
        report["Env Step Time"] = tm["Reset"] + tm["Second Half"]
        for name, val in tm.items():
            report["Timing/Collect " + name] = val
        if self.rewardTuner:
            self.rewardTuner.record(report, tuneSums, numSteps)
        return numSteps * int(self.trainMask.sum())

    # _keep() for the observations, rounded to fp16 on the way if collectHalf
    def _keepObs(self):
        view = self.envSet.obs
        if not self.collectHalf:
            return self._keep("obs", view)
        spare = self.spare["obs"]
        buf = spare.pop() if spare else np.empty(view.shape, np.float16)
        # One "step" gathered in order on this thread: a vectorized, GIL-free cast
        sim.gatherRows([view], self.allPlayers, self.oneStep, self.allPlayers, buf, 1)
        return buf

    # A copy of an env view that lives in self.steps[key] until takeEpisodes() is done with it
    def _keep(self, key, view):
        spare = self.spare[key]
        buf = spare.pop() if spare else np.empty_like(view)
        np.copyto(buf, view)
        return buf

    # LearnerConfig.checkBehaviourLogProbs: the log probs the actor stored must be
    # the ones the acting weights give for the sampled actions (training's ratio and
    # clip are measured against them). Eager recompute on a few trainable players
    @torch.no_grad()
    def _checkBehaviourLogProbs(self, report, models, obs, masks, actions, logProbs):
        rows = np.flatnonzero(self.trainMask)
        rows = self.collectRng.choice(rows, size=min(256, len(rows)), replace=False)
        dev = self.device
        with torch.autocast("cuda", enabled=self.ppo.useFP16 and dev.type == "cuda"):
            probs = policyProbs(models, torch.from_numpy(obs[rows]).to(dev),
                                torch.from_numpy(masks[rows]).to(dev).bool(), self.ppo.cfg.policyTemperature)
        taken = torch.from_numpy(actions[rows].astype(np.int64)).to(dev).unsqueeze(-1)
        ref = probs.float().log().gather(-1, taken).flatten().cpu().numpy()
        err = np.abs(ref - logProbs[rows])
        report.addAvg("Debug/Behaviour LogProb Err", float(err.mean()))
        if not np.isfinite(err).all() or err.max() > 0.05 or err.mean() > 5e-3:
            raise RuntimeError(f"Stored behaviour log probs don't match the acting weights: "
                               f"mean |err| {err.mean():.3g}, max {err.max():.3g}")

    # Same check for the past-opponent actors: every version's players must get that
    # version's log probs back (the batched launch/fetch in collect(), and the slices of
    # a stacked actor). Externals behind an obs adapter have no members, they're skipped
    @torch.no_grad()
    def _checkOpponentLogProbs(self, report, unit, obs, masks, actions, logProbs):
        if not isinstance(unit.actor, GraphedActor) or logProbs is None:
            return
        dev = self.device
        for versionId, policy, span in unit.members:
            rows = np.arange(span.start, span.stop)
            rows = self.collectRng.choice(rows, size=min(64, len(rows)), replace=False)
            players = unit.playerIdx[rows]
            with torch.autocast("cuda", enabled=policy.useFP16 and dev.type == "cuda"):
                probs = policyProbs(policy.models, torch.from_numpy(obs[players]).to(dev),
                                    torch.from_numpy(masks[players]).to(dev).bool(), policy.temperature)
            taken = torch.from_numpy(actions[rows].astype(np.int64)).to(dev).unsqueeze(-1)
            ref = probs.float().log().gather(-1, taken).flatten().cpu().numpy()
            err = np.abs(ref - logProbs[rows])
            report.addAvg("Debug/Opponent LogProb Err", float(err.mean()))
            if not np.isfinite(err).all() or err.max() > 0.05 or err.mean() > 5e-3:
                raise RuntimeError(f"Opponent {versionId} log probs don't match its weights: "
                                   f"mean |err| {err.mean():.3g}, max {err.max():.3g}")

    def addRewardMetrics(self, report):
        lastRewards = self.envSet.getLastRewards()
        games = self.collectRng.integers(len(lastRewards), size=min(len(lastRewards), self.cfg.maxRewardSamples))
        for name, val in zip(self.envSet.rewardNames, lastRewards[games].mean(0)):
            report.addAvg("Rewards/" + name, val)

    # The finished episodes as one flat batch
    def takeEpisodes(self):
        return self._planEpisodes()()

    # Same, but the batch is built on the gather worker and a future is returned. The
    # bookkeeping is already done on return, so collect() can carry on right away
    def takeEpisodesAsync(self):
        # Drop finished gathers before planning: a future holds its batch's pinned
        # buffers, which this batch's allocation should be able to reuse. Failed ones
        # stay listed, so drainGathers() raises even if nobody read them
        self.gatherFutures = [f for f in self.gatherFutures if not f.done() or f.exception()]
        future = self.gatherExecutor.submit(self._planEpisodes())
        self.gatherFutures.append(future)
        return future

    # Waits for every outstanding gather and raises its error. Only with no collector
    # thread running
    def drainGathers(self):
        futures, self.gatherFutures = self.gatherFutures, []
        for future in futures:
            future.result()

    # Works out which steps belong in the batch and advances the bookkeeping. Returns
    # the function that builds the batch (and must run before the next one's). Only the
    # bookkeeping happens here: the rest runs on the gather worker in takeEpisodesAsync
    def _planEpisodes(self):
        steps = self.steps
        terminals = np.stack(steps["terminals"])
        numSteps, numPlayers = terminals.shape

        hasTerm = terminals != 0
        lastTerm = numSteps - 1 - np.argmax(hasTerm[::-1], axis=0)
        lastTerm[~hasTerm.any(0)] = -1
        # Snapshots: collect() moves these on while the batch is being built
        epStart, stepBase = self.epStart.copy(), self.stepBase
        # Past-opponent players (trainMask False) don't get gathered
        counts = np.where((lastTerm >= epStart) & self.trainMask, lastTerm - epStart + 1, 0)

        # Masked players don't get gathered, but their bookkeeping still advances, or
        # their stuck epStart would pin cut at 0 and nothing would ever be freed
        newStart = np.where(lastTerm >= epStart, lastTerm + 1, epStart)
        cut = newStart.min()
        # The copy below reads these lists, whatever happens to self.steps meanwhile
        sources = {key: vals[:] for key, vals in steps.items()}
        for vals in steps.values():
            del vals[:cut]
        self.epStart = newStart - cut
        self.stepBase += cut

        def gather():
            # Rows are ordered by player, then step: player p's rows start at first[p]
            total = counts.sum()
            first = np.cumsum(counts) - counts
            playerIdx = np.repeat(np.arange(numPlayers, dtype=np.int64), counts)
            stepIdx = np.arange(total) + np.repeat(epStart - first, counts)
            # The same rows listed step by step (order), step t's at bounds[t]:bounds[t + 1]
            grid = np.arange(numSteps)[:, None]
            covered = (grid >= epStart) & (grid < epStart + counts)
            t, p = np.nonzero(covered)
            order = ((first - epStart)[p] + t).astype(np.int64, copy=False)
            bounds = np.zeros(numSteps + 1, np.int64)
            np.cumsum(covered.sum(1), out=bounds[1:])
            active = np.flatnonzero(np.diff(bounds))

            exp = {}
            for key, vals in sources.items():
                shape = (total,) + vals[0].shape[1:]
                # Keys destined for the GPU land in fresh pinned buffers (torch's caching
                # host allocator reuses the blocks, and tracks pending async copies, so
                # this is cheap and safe even while the previous batch is still uploading)
                if self.pinExp and key in self.uploadKeys:
                    dtype = torch.float16 if key == "obs" and self.obsHalf else torch.from_numpy(vals[0]).dtype
                    exp[key] = torch.empty(shape, dtype=dtype, pin_memory=True)
                else:
                    exp[key] = np.empty(shape, vals[0].dtype)

            truncRows = np.flatnonzero(terminals[stepIdx, playerIdx] == 2)
            # collect() only ever adds later keys to this dict meanwhile
            exp["truncNextObs"] = np.array(
                [self.truncNextObs.pop((stepBase + stepIdx[r], playerIdx[r])) for r in truncRows], np.float32
            ).reshape(len(truncRows), self.envSet.obsSize)
            exp["truncRows"] = truncRows

            for key, vals in sources.items():
                out = exp[key]
                if isinstance(out, torch.Tensor):
                    out = out.numpy()
                if out.ndim > 1:
                    # Converts to fp16 where the steps are fp32 and the buffer fp16, GIL released
                    sim.gatherRows(vals, order, bounds, playerIdx, out, self.gatherThreads)
                else:
                    for step in active:
                        rows = order[bounds[step]:bounds[step + 1]]
                        out[rows] = vals[step][playerIdx[rows]]
            # Everything is copied out, so these buffers are free again. Only now:
            # collect() may be running, and would overwrite them
            for key, spare in self.spare.items():
                spare.extend(sources[key][:cut])
            return exp

        return gather

    # The consumption half of an iteration: value pass, uploads, GAE and the PPO
    # update. Runs on the learner thread; safe to call while a collector thread
    # gathers the next batch (all shared GPU state is either read-only here or
    # only written here)
    def consume(self, exp, report):
        cfg = self.cfg
        dev = self.device
        consumeStart = time.perf_counter()
        timer = PhaseTimer(dev, self.overlapped)  # Throttled in overlap mode, see PhaseTimer

        def upload(arr):
            # Pinned tensors from takeEpisodes() copy across asynchronously
            if isinstance(arr, torch.Tensor):
                return arr.to(dev, non_blocking=True)
            return torch.from_numpy(arr).to(dev)

        tObs = upload(exp["obs"])
        timer.mark("Obs Upload")
        valuesGPU = self.ppo.valuesBatched(tObs)  # Queued on the main stream, runs while we upload below
        timer.mark("Value Pass")

        # Upload the learn inputs that don't depend on the values (GAE's advantages do)
        # on a side stream, so the copies overlap the value pass instead of running after it
        copyStream = self.copyStream
        if copyStream is not None:
            with torch.cuda.stream(copyStream):
                tMasks = upload(exp["masks"]).bool()
                tActions = upload(exp["actions"]).long()
                tLogProbs = upload(exp["logProbs"])
                tTruncObs = torch.from_numpy(exp["truncNextObs"]).to(dev)

            # Everything below (truncated value pass, learn) runs on the main stream,
            # so order it after the uploads and mark the tensors for the allocator
            mainStream = torch.cuda.current_stream()
            mainStream.wait_stream(copyStream)
            for tensor in (tMasks, tActions, tLogProbs, tTruncObs):
                tensor.record_stream(mainStream)
        else:
            tMasks = upload(exp["masks"]).bool()
            tActions = upload(exp["actions"]).long()
            tLogProbs = upload(exp["logProbs"])
            tTruncObs = torch.from_numpy(exp["truncNextObs"]).to(dev)

        # Queued before the first sync below: the truncation-value kernels run during
        # the main values' transfer, instead of paying a second round trip + device
        # sync after it
        truncValuesGPU = self.ppo.valuesBatched(tTruncObs)
        timer.mark("Trunc Value Pass")
        t = time.perf_counter()
        values = valuesGPU.cpu().numpy()  # Waits for both queued passes
        truncValues = np.zeros_like(values)
        truncValues[exp["truncRows"]] = truncValuesGPU.cpu().numpy()
        report["Timing/Values Wait"] = time.perf_counter() - t
        timer.collect(report)

        t = time.perf_counter()
        returnStd = self.returnStat.std() if self.returnStat else 1
        # The gamma ramp (see PPOConfig.gammaEnd): the effective gamma for this
        # iteration's GAE, reported so the ramp shows in wandb and the console
        gamma = self.ppo.gaeGammaAt(self.totalTimesteps)
        advantages, returns, clipPortion = sim.gae(
            exp["rewards"], exp["terminals"], values, truncValues,
            gamma, cfg.ppo.gaeLambda, returnStd, cfg.ppo.rewardClipRange
        )
        report["GAE Time"] = time.perf_counter() - t
        report["GAE Gamma"] = gamma
        report["Clipped Reward Portion"] = clipPortion

        t = time.perf_counter()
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
        report["Timing/Report Stats"] = time.perf_counter() - t

        t = time.perf_counter()
        # GAE outputs stage through pinned buffers so the host->device copies run
        # asynchronously (pageable .to(dev) blocks the learner thread), the same
        # trick as the experience uploads. Fresh tensors each iteration, consumed by
        # learn() on this same stream
        pullWeight = 0
        # An exploiter phase trains without the pull: it's the main agent's anchor,
        # and the exploiter's job is to leave the main agent's behaviour behind
        teacherPull = None if self.exploiting else self.teacherPull
        if teacherPull is not None:
            pullWeight = transferPullWeightAt(cfg, self.totalTimesteps, self.pullAnchor)
            # Fade done: a weight this small does nothing, so stop paying for the
            # teacher's forward too (only when no permanent end weight is configured)
            if cfg.transferPullEndWeight == 0 and pullWeight <= TRANSFER_PULL_FREE_WEIGHT:
                self._freeTeacherPull()
                teacherPull = None
                pullWeight = 0
        report["Teacher Pull Weight"] = pullWeight if teacherPull is not None else 0
        learnExp = {
            "obs": tObs,
            "masks": tMasks,
            "actions": tActions,
            "logProbs": tLogProbs,
            "advantages": pinUpload(advantages, dev),
            "targetValues": pinUpload(targetValues, dev),
        }
        self.ppo.learn(learnExp, report, teacherPull, pullWeight)
        report["PPO Learn Time"] = time.perf_counter() - t
        report["Consumption Time"] = time.perf_counter() - consumeStart

    # Frees the pull teacher (fade complete, teardown). Only ever called between
    # iterations on the learner thread or after the loops and collector have
    # stopped, so no learn() can still be using it
    def _freeTeacherPull(self):
        if self.teacherPull is None:
            return
        self.teacherPull = None
        if self.device.type == "cuda":
            with GRAPH_CAPTURE_LOCK:  # Never while the collector is capturing a graph
                torch.cuda.empty_cache()
        print("Learner: teacher pull ended, teacher freed")

    # Re-arms the teacher pull on resume from the anchor saved in stats.json.
    # Skips the rebuild entirely when the restored position is already past the
    # free threshold (never load a teacher just to free it on the first consume),
    # and drops the pull loudly if the teacher can't be reloaded
    def _loadTeacherPull(self, stats):
        cfg = self.cfg
        if cfg.transferPullWeight <= 0 or "teacherPull" not in stats:
            return
        info = stats["teacherPull"]
        anchor = info["startTimesteps"]
        weight = transferPullWeightAt(cfg, self.totalTimesteps, anchor)
        if cfg.transferPullEndWeight == 0 and weight <= TRANSFER_PULL_FREE_WEIGHT:
            print(" > Teacher pull already faded out, not reloading the teacher")
            return
        try:
            path = findTeacherPath(info["path"], cfg.transferFrom)
            teacher, _ = loadTeacher(
                path, self.envSet.numActions, self.device,
                self.envSet.obsQuerySize, self.envSet.obsTokenSize,
                {"obs": self.envSet.obsVersion, "actionTable": self.envSet.actionTableHash})
            adapter = makeObsAdapter(
                self.envSet.obsSize, self.envSet.numPlayers // len(self.envSet.arenaPlayerStartIdx),
                teacher.obsSize, context="Teacher pull", studentObsVersion=self.envSet.obsVersion)
            if adapter is not None and teacher.cfg.attention:
                raise RuntimeError("Cross-team-size projection isn't supported for attention obs")
            self.teacherPull = TeacherPull(teacher, adapter, cfg.transferPullValueWeight)
            self.pullAnchor = anchor
            self.pullTeacherPath = path
            print(f' > Teacher pull re-armed from "{path}" (weight {weight:.3g})')
        except Exception:
            print("!" * 70)
            print(f"Learner: TEACHER PULL DROPPED - couldn't reload \"{info['path']}\":\n"
                  + traceback.format_exc()
                  + "Training continues WITHOUT the pull; Teacher Pull Weight reports 0 "
                  "from here on, and the next save drops the teacherPull key")
            print("!" * 70)

    # Shared iteration tail: counters, version saves and the adaptive controllers
    def endIteration(self, report, stepsCollected):
        if self.exploiting:
            # Main counters, schedules, versions, ratings and early stop are all
            # frozen during an exploiter phase; only the exploiter's own step count
            # and the controllers (restored with the main state afterwards) move
            report["Collected Timesteps"] = stepsCollected
            report["Total Timesteps"] = self.totalTimesteps
            report["Total Iterations"] = self.totalIterations
            if self.entropyController:
                self.entropyController.onIteration(report, self.totalTimesteps)
            if self.klController:
                self.klController.onIteration(report)
            self.exploiter.onIteration(report, stepsCollected)
            # As prevTimesteps: equal to the (frozen) current count, so presentIteration
            # sees no tsPerSave boundary crossed
            return self.totalTimesteps

        prevTimesteps = self.totalTimesteps
        self.totalTimesteps += stepsCollected
        self.totalIterations += 1
        report["Collected Timesteps"] = stepsCollected
        report["Total Timesteps"] = self.totalTimesteps
        report["Total Iterations"] = self.totalIterations

        if self.versions:
            self.versions.onIteration(report, self.totalTimesteps, prevTimesteps)
        # After the skill matches, which write this iteration's Rating/* keys
        if self.earlyStop:
            self.earlyStop.onIteration(report, self.totalTimesteps, self.versions)
        if self.opponents:
            if self.overlapped:
                # Opponent actor rebuilds capture CUDA graphs, which belongs on the
                # collector thread; collect() picks this up between passes
                self.opponents.refreshDue = True
            else:
                self.opponents.refresh(report)
        if self.rewardTuner:
            self.rewardTuner.onIteration(report)
        # Entropy first: the LR controller reads its target for the growth gate
        if self.entropyController:
            self.entropyController.onIteration(report, self.totalTimesteps)
        if self.klController:
            self.klController.onIteration(report)
        if self.exploiter is not None:
            self.exploiter.onMainIteration(report, self.totalTimesteps, prevTimesteps)
        return prevTimesteps

    def iteration(self):
        report = Report()

        # Before collect/learn, so this iteration trains at the LR matching totalTimesteps
        self.ppo.applyLRDecay(self.totalTimesteps, report,
                              self.klController.factor if self.klController else 1)
        if self.rewardScheduler:
            self.rewardScheduler.apply(self.totalTimesteps, report)

        collectStart = time.perf_counter()
        stepsCollected = self.collect(report)
        t = time.perf_counter()
        exp = self.takeEpisodes()
        report["Timing/Take Episodes"] = time.perf_counter() - t
        collectionTime = time.perf_counter() - collectStart

        self.consume(exp, report)

        report["Collection Time"] = collectionTime
        report["Collection Steps/Second"] = stepsCollected / collectionTime
        report["Consumption Steps/Second"] = stepsCollected / report["Consumption Time"]
        report["Overall Steps/Second"] = stepsCollected / (collectionTime + report["Consumption Time"])

        prevTimesteps = self.endIteration(report, stepsCollected)
        return report, prevTimesteps

    # True once 'Q' was pressed or quitEvent was set
    def quitRequested(self):
        quit = self.quitEvent.is_set()
        try:
            while msvcrt is not None and msvcrt.kbhit():
                key = msvcrt.getwch().upper()
                if key == "Q":
                    quit = True
                elif key == "B":
                    self.backupEvent.set()
        except OSError:
            pass  # No console attached (piped/bench runs) - nothing to read
        return quit

    # Display, send and (if due) save one finished iteration. Returns True on quit
    def presentIteration(self, report, prevTimesteps):
        cfg = self.cfg
        quit = self.quitRequested()

        report.finish()
        exploiting = self.exploiting
        if self.metrics:
            if exploiting:
                # Own key space, so the main agent's charts only ever show main training
                sendReport = Report()
                sendReport.data = {(k if k.startswith("Exploiter/") else "Exploiter/" + k): v
                                   for k, v in report.data.items()}
                self.metrics.send(sendReport)
            else:
                self.metrics.send(report)
        report.display(displayRows)

        if exploiting:
            # The main checkpoint this phase started from is already on disk and
            # nothing of the main state changes during a phase, so only the
            # exploiter's progress needs saving (a restart resumes the phase)
            if quit or self.exploiter.saveDue:
                self.exploiter.saveProgress()
            self.backupIfDue(prevTimesteps)
            return quit

        # Same weights the skill matches just rated: nothing learns between
        # endIteration and here, in either loop
        es = self.earlyStop
        if es and es.bestDue:
            es.bestDue = False
            print(f"EarlyStop: new best Elo ({es.bestInfo}), saving to \"{es.bestFolder}\"")
            self.save(es.bestFolder, prune=False)
        if es and es.stopDue:
            es.stopDue = False
            print(es.stopBanner(self.totalTimesteps))
            quit = True

        if cfg.checkpointFolder and (quit or self.totalTimesteps // cfg.tsPerSave > prevTimesteps // cfg.tsPerSave):
            self.save()
        self.backupIfDue(prevTimesteps)
        return quit

    # Makes the backup asked for with 'B' and/or the tsPerBackup one
    def backupIfDue(self, prevTimesteps):
        cfg = self.cfg
        manual = self.backupEvent.is_set()
        auto = cfg.tsPerBackup > 0 and self.totalTimesteps // cfg.tsPerBackup > prevTimesteps // cfg.tsPerBackup
        if manual or auto:
            self.backupEvent.clear()
            self.backup(auto=not manual)

    # A failed backup (full disk, locked file) is reported and training carries on.
    # During an exploiter phase it holds the main checkpoint the phase started from
    # plus the phase's progress
    def backup(self, auto=False):
        cfg = self.cfg
        if not cfg.checkpointFolder or not cfg.backupFolder:
            print("Backup: needs cfg.checkpointFolder and cfg.backupFolder")
            return None
        try:
            if self.exploiting:
                self.exploiter.saveProgress()
            elif self.lastSavedTimesteps != self.totalTimesteps:
                self.save()
            print("Backing up...")
            weights = dict(self.rewardScheduler.last) if self.rewardScheduler else {}
            if self.rewardTuner:
                weights.update(self.rewardTuner.indexWeights())
            folder = self.backups.write(cfg, cfg.checkpointFolder, cfg.backupFolder,
                                        self.totalTimesteps, weights, auto)
            print(f' > Backed up to "{os.path.abspath(folder)}"')
            if auto:
                pruneAutoBackups(cfg.backupFolder, cfg.backupsToKeep)
            return folder
        except Exception:
            print("Backup: FAILED, training continues:\n" + traceback.format_exc())
            return None

    def start(self, stepCallback=None):
        self.stepCallback = stepCallback or self.stepCallback
        cfg = self.cfg
        print("Learner::Start():")
        print(f"\tObs size: {self.envSet.obsSize}")
        print(f"\tAction amount: {self.envSet.numActions}")
        if cfg.renderMode:
            print("\t(Render mode enabled)")
            return self.render()

        # Pre-train from the transfer source before any RL (fresh runs only)
        if self.transferPath:
            runDistillation(self, self.transferPath)
            self.transferPath = ""
            if cfg.checkpointFolder:
                self.save()  # Keeps the distilled baseline even if the run dies early

        print("Press 'Q' to save and quit, 'B' to back up!")

        if cfg.overlapCollectAndLearn and self.device.type == "cuda":
            return self.startOverlapped()

        try:
            self._armHangDump()
            while True:
                report, prevTimesteps = self.iteration()
                if self.presentIteration(report, prevTimesteps):
                    return
                if self.exploiter is not None and self.exploiter.switchDue:
                    self.exploiter.switch()  # Sequential: nothing else is running
                self._armHangDump()
        except Exception:
            # KeyboardInterrupt and friends pass through untouched (fast exit, no
            # save); a real crash tries to keep the progress since the last save
            traceback.print_exc()
            self.emergencySave()
            raise
        finally:
            faulthandler.cancel_dump_traceback_later()
            self._freeTeacherPull()
            if self.metrics:
                self.metrics.finish()

    # (Re)arms the hang watchdog (see LearnerConfig.hangDumpSeconds)
    def _armHangDump(self):
        if self.cfg.hangDumpSeconds > 0:
            faulthandler.dump_traceback_later(self.cfg.hangDumpSeconds, repeat=True)

    def startOverlapped(self):
        """Two-thread training: the collector gathers the next batch with a frozen
        snapshot of the policy while the learner thread consumes the current one.
        Collection is CPU-bound and learning GPU-bound, so both sides overlap
        almost fully instead of alternating. The snapshot's weights are copied
        in place after each learn, ordered on the collector's stream so every
        replay sees one coherent weight set."""
        self.overlapped = True
        self.ppo.throttleGPU = True  # Bounded learner queue, see PhaseTimer

        # Frozen policy the collector acts with: its own model copies (no critic -
        # policyProbs only needs the shared head and policy), graph-captured once
        # up front, before any thread is running
        snapModels = self.ppo.copyPolicy()
        snapPolicy = StaticPolicy(snapModels, self.ppo.device, self.ppo.useFP16, self.ppo.cfg.policyTemperature)
        # High priority: the collector's small per-pass replays get scheduled ahead
        # of the learn kernels queued on the default stream, instead of waiting out
        # whole learner kernels. The graphs must be CAPTURED on this stream for that
        # to apply (see GraphedActor), so the actor is built under it
        collectorStream = torch.cuda.Stream(priority=-1)
        with torch.cuda.stream(collectorStream):
            actor = makeActorFor(snapPolicy, self.envSet.numPlayers, self.envSet.obsSize, self.envSet.numActions)
        torch.cuda.current_stream().wait_stream(collectorStream)
        # The active opponent manager plus, when exploiter phases exist, whichever
        # of main/exploiter is parked - its graphs are replayed later on this stream too
        managers = {id(m): m for m in (self.opponents,
                                       self.exploiter.mainOpponents if self.exploiter else None,
                                       self.exploiter.opponents if self.exploiter else None)
                    if m is not None}
        for manager in managers.values():
            if manager.groups:
                # Opponent graphs built so far were captured at normal priority: drop
                # them and let the collector re-deploy under its stream on its first pass
                manager.dropActors()
                manager.refreshDue = True

        collectorErrors = []
        # Serializes snapshot publishes against the collector's replays (see collect())
        actorLock = threading.Lock()
        snapParams = [p for name in snapModels for p in snapModels[name].parameters()]
        liveParams = [p for name in snapModels for p in self.ppo.models[name].parameters()]

        # Copies the live weights into the collector's snapshot, ordered on the
        # collector's stream (see the publish after consume() below)
        def publishSnapshot():
            learnerStream = torch.cuda.current_stream()
            with actorLock:
                collectorStream.wait_stream(learnerStream)
                with torch.cuda.stream(collectorStream), torch.no_grad():
                    torch._foreach_copy_(snapParams, liveParams, non_blocking=True)
                learnerStream.wait_stream(collectorStream)

        # Per collector thread: its stop flag, queue and lag credits. An exploiter
        # phase switch stops the collector, throws away what it gathered under the
        # old regime and starts a fresh one; everything above outlives the switch
        def spawnCollector():
            # Bounds the policy lag to one update: batch n may only start once the
            # learner has published the weights from batch n-2, so every batch is
            # collected (mostly) with the policy one update behind the one that trains
            # on it. Without this the queue slot let the collector run a second batch
            # ahead when collection is the faster side - two updates of lag, for no
            # throughput gain (the steady-state rate is set by the slower side either way)
            run = SimpleNamespace(expQueue=queue.Queue(maxsize=1), stopEvent=threading.Event(),
                                  credits=threading.Semaphore(2))
            run.thread = threading.Thread(target=collectWorker, args=(run.expQueue, run.stopEvent, run.credits),
                                          daemon=True)
            run.thread.start()
            return run

        def collectWorker(expQueue, stopEvent, credits):
            try:
                while not stopEvent.is_set():
                    colReport = Report()
                    t = time.perf_counter()
                    while not credits.acquire(timeout=0.5):
                        if stopEvent.is_set():
                            return
                    # Time spent blocked on the learner: > 0 means learning is the bottleneck
                    colReport["Timing/Collector Idle"] = time.perf_counter() - t
                    t = time.perf_counter()
                    stepsCollected = self.collect(colReport, actor, collectorStream, stopEvent, actorLock, snapModels)
                    if stepsCollected == 0:
                        break
                    tTake = time.perf_counter()
                    exp = self.takeEpisodesAsync()
                    colReport["Timing/Take Episodes"] = time.perf_counter() - tTake
                    colReport["Collection Time"] = time.perf_counter() - t
                    while not stopEvent.is_set():
                        try:
                            expQueue.put((stepsCollected, exp, colReport), timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except Exception:
                collectorErrors.append(traceback.format_exc())
                print(collectorErrors[-1])
            finally:
                stopEvent.set()
                try:
                    expQueue.put_nowait(None)  # Unblocks the learner if it's waiting
                except queue.Full:
                    pass

        self.lastIterWall = time.perf_counter()
        run = spawnCollector()
        collectorExited = True

        # Inner finally stops the collector BEFORE the outer except can save: the
        # emergency save then runs with no other thread touching the learner state
        try:
            try:
                waitStart = time.perf_counter()  # Reset after each iteration, not per get() retry
                self._armHangDump()
                while True:
                    try:
                        item = run.expQueue.get(timeout=0.5)
                    except queue.Empty:
                        if run.stopEvent.is_set():
                            break
                        continue
                    if item is None:
                        break
                    stepsCollected, exp, report = item
                    # Time spent waiting for experience: > 0 means collection is the bottleneck
                    report["Timing/Learner Idle"] = time.perf_counter() - waitStart
                    gatherStart = time.perf_counter()
                    exp = exp.result()  # Raises here if the gather failed
                    report["Timing/Learner Gather Wait"] = time.perf_counter() - gatherStart

                    self.ppo.applyLRDecay(self.totalTimesteps, report,
                                          self.klController.factor if self.klController else 1)
                    if self.rewardScheduler:
                        # Applies while the collector is already gathering the next batch,
                        # so weights are one iteration (~timestepsPerIteration) behind the
                        # schedule anchor - negligible against schedules spanning billions
                        self.rewardScheduler.apply(self.totalTimesteps, report)

                    self.consume(exp, report)

                    # Publish the fresh weights to the snapshot the collector acts with,
                    # ordered on the collector's stream: after the learn kernels that
                    # produced them and before the next replay, so a replay never sees a
                    # half-updated weight set. The wait back keeps the next learn's
                    # optimizer writes from racing these copies
                    # One fused multi-tensor copy instead of a launch per parameter.
                    # The lock makes the copies atomic with respect to the
                    # collector's replays (launches from two threads onto one stream
                    # interleave otherwise); it's held only while enqueuing
                    publishSnapshot()
                    if self.cfg.checkBehaviourLogProbs > 0:
                        # Debug: the publish must have landed in full
                        collectorStream.synchronize()
                        if not all(torch.equal(s, l) for s, l in zip(snapParams, liveParams)):
                            raise RuntimeError("Snapshot publish didn't match the live weights")
                    run.credits.release()  # Lets the collector start the batch after the one in flight

                    wall = time.perf_counter()
                    report["Collection Steps/Second"] = stepsCollected / report["Collection Time"]
                    report["Consumption Steps/Second"] = stepsCollected / report["Consumption Time"]
                    # Wall rate between iteration completions: the honest throughput
                    # measure while collection and consumption overlap
                    report["Overall Steps/Second"] = stepsCollected / max(wall - self.lastIterWall, 1e-9)
                    self.lastIterWall = wall

                    prevTimesteps = self.endIteration(report, stepsCollected)
                    if self.presentIteration(report, prevTimesteps):
                        break

                    if self.exploiter is not None and self.exploiter.switchDue:
                        # Stop the collector and drop whatever it gathered (or is
                        # gathering) under the old regime, switch with no other
                        # thread touching the learner, then act with the new live
                        # weights (main restored, or the exploiter) from the start
                        run.stopEvent.set()
                        if not joinThreadLoud(run.thread, "collector"):
                            collectorExited = False
                            raise RuntimeError("Collector didn't stop for the exploiter phase switch")
                        if collectorErrors:
                            break  # Raised from the finally below
                        self.drainGathers()  # Batches dropped here still own step buffers
                        self.exploiter.switch()
                        publishSnapshot()
                        collectorStream.synchronize()
                        run = spawnCollector()
                        self.lastIterWall = time.perf_counter()
                    waitStart = time.perf_counter()
                    self._armHangDump()
            finally:
                faulthandler.cancel_dump_traceback_later()
                run.stopEvent.set()
                if collectorExited:
                    collectorExited = joinThreadLoud(run.thread, "collector")
                if collectorExited:
                    try:
                        self.drainGathers()
                    except Exception:
                        # Printed, not raised: it would mask the exception in flight
                        print("Learner: a gather failed:\n" + traceback.format_exc())
                # After the join: every learn() that used the teacher has finished
                # (they all run on this thread), so freeing it can't race one
                self._freeTeacherPull()
                if self.metrics:
                    self.metrics.finish()
                if collectorErrors:
                    if sys.exc_info()[1] is None:
                        # No learner exception in flight: the collector failure is
                        # the root cause; raising here would mask it otherwise
                        raise RuntimeError("Collector thread failed:\n" + collectorErrors[0])
                    print("Learner: collector also failed (original exception is the one raised):\n"
                          + collectorErrors[0])
        except Exception:
            traceback.print_exc()
            if collectorExited:
                self.emergencySave()
            else:
                print("Learner: collector was abandoned mid-shutdown, skipping the emergency save")
            raise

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
                        savedFolder = cfg.checkpointFolder
                        cfg.checkpointFolder = os.path.dirname(newest)
                        try:
                            with contextlib.redirect_stdout(None):
                                self.load()
                        except Exception as e:
                            # Pruned mid-read, truncated stats.json, mismatched model
                            # config...: keep the previous save playing and retry at
                            # the next reset instead of crashing the render loop
                            cfg.checkpointFolder = savedFolder
                            print(f"\nRender: failed to load \"{newest}\" ({e!r}), keeping the previous save")
                        else:
                            self.renderSave = newest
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

            if self.quitRequested():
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

    # True while an exploiter phase runs: the live model is the exploiter, not main
    @property
    def exploiting(self):
        return self.exploiter is not None and self.exploiter.active

    # What a models.pt holds: the PPO state plus the env identity it was trained on
    def modelState(self):
        state = self.ppo.state()
        state["envVersions"] = {"obs": self.envSet.obsVersion, "actionTable": self.envSet.actionTableHash}
        return state

    # Restarts every game from a fresh state and drops all carried-over partial
    # episodes: an exploiter phase switch changes who controls which player, so
    # data from the old regime must never reach the next training batch. No
    # collector thread may be running
    def resetAllGames(self):
        self.envSet.terminals[:] = 2  # Truncated: the next reset() re-randomizes every arena
        for vals in self.steps.values():
            vals.clear()
        self.stepBase = 0
        self.epStart[:] = 0
        self.epLen[:] = 0
        self.truncNextObs.clear()
        self.restagger()

    # Random first-episode truncation step per game (see the constructor)
    def restagger(self):
        self.staggerStep = 0
        self.staggerSchedule = None
        if self.cfg.staggerFirstEpisodes:
            self.staggerSchedule = {}
            numGames = len(self.envSet.arenaPlayerStartIdx)
            for game, phase in enumerate(self.rng.integers(1, self.maxEpisodeLength + 1, numGames)):
                self.staggerSchedule.setdefault(int(phase), []).append(game)

    def save(self, folder=None, prune=True):
        if folder is None:
            self.lastSavedTimesteps = self.totalTimesteps
        folder = folder or os.path.join(self.cfg.checkpointFolder, str(self.totalTimesteps))
        print(f'Saving to folder "{folder}"...')
        os.makedirs(folder, exist_ok=True)
        stats = {
            "totalTimesteps": self.totalTimesteps, "totalIterations": self.totalIterations, "runId": self.runId,
            "runName": self.runName,
            "tickSkip": self.cfg.tickSkip, "actionDelay": self.cfg.actionDelay,
        }
        if self.returnStat:
            stats["returnStat"] = vars(self.returnStat)
        if self.versions:
            stats["skillRatings"] = self.versions.curRatings
            stats["skillHistory"] = self.versions.skillState()
            self.versions.save()
        if self.entropyController:
            stats["entropyController"] = self.entropyController.state()
        if self.rewardTuner:
            stats["rewardTuner"] = self.rewardTuner.state()
        if self.klController:
            stats["klController"] = self.klController.state()
        if self.earlyStop:
            stats["earlyStop"] = self.earlyStop.state()
        # Written only while the pull is armed: after a drop (teacher reload
        # failed) the key disappears, so restarts don't retry a broken path
        if self.teacherPull is not None:
            stats["teacherPull"] = {"path": savedTeacherPath(self.pullTeacherPath), "startTimesteps": self.pullAnchor}
        # Both files renamed into place: a crash mid-save can leave a folder missing
        # a file, but never a truncated one (the root cause of corrupt stats.jsons)
        with open(os.path.join(folder, "stats.json.tmp"), "w") as f:
            json.dump(stats, f, indent=4)
        os.replace(os.path.join(folder, "stats.json.tmp"), os.path.join(folder, "stats.json"))
        # Written last, so render mode never reads a save without its stats.
        # envVersions records the obs layout + action table identity this model was
        # trained on, so loading it as a teacher/external opponent against a
        # different environment is a startup error instead of silent garbage
        torch.save(self.modelState(), os.path.join(folder, "models.pt.tmp"))
        os.replace(os.path.join(folder, "models.pt.tmp"), os.path.join(folder, "models.pt"))

        if prune and self.cfg.checkpointsToKeep > 0:  # 0 and -1 both mean keep all
            for ts in self.checkpointDirs()[:-self.cfg.checkpointsToKeep]:
                try:
                    shutil.rmtree(os.path.join(self.cfg.checkpointFolder, str(ts)))
                except OSError as e:
                    # Windows: a file held open (render mode reading it) can't be
                    # deleted - warn and retry at the next save instead of dying
                    print(f"Learner: couldn't prune old checkpoint {ts} ({e!r}), will retry next save")
        print(" > Done.")

    # Crash-path save: a distinct folder (non-digit name, so checkpointDirs() and
    # normal pruning never see it), time-bounded so a hung save can't stall
    # teardown, and capped so a crash loop can't fill the disk. Files land through
    # save()'s atomic writes, so an abandoned attempt is missing-file at worst
    def emergencySave(self):
        if not self.cfg.checkpointFolder:
            return
        exploiting = self.exploiting
        if exploiting:
            # The live weights are the exploiter's: never write them as a main
            # checkpoint. The phase's starting main checkpoint is already on disk
            folder = self.exploiter.currentFolder
            print(f"Learner: crash during an exploiter phase, attempting to save its progress to \"{folder}\"...")
        else:
            folder = os.path.join(self.cfg.checkpointFolder, f"emergency-{int(time.time())}")
            print(f"Learner: crash detected, attempting emergency save to \"{folder}\"...")

        def run():
            try:
                if exploiting:
                    self.exploiter.saveProgress()
                else:
                    self.save(folder, prune=False)
            except Exception:
                print("Learner: emergency save failed:\n" + traceback.format_exc())

        # Daemon + join: the timeout can actually be honored because nothing has
        # to interrupt the save thread, only stop waiting for it
        saveThread = threading.Thread(target=run, daemon=True)
        saveThread.start()
        saveThread.join(timeout=_EMERGENCY_SAVE_TIMEOUT_S)
        if saveThread.is_alive():
            print(f"Learner: emergency save to \"{folder}\" didn't finish in "
                  f"{_EMERGENCY_SAVE_TIMEOUT_S}s, abandoning it "
                  "(the folder may be incomplete - check it before relying on it)")

        # Cap: keep the 3 newest emergency saves
        try:
            emergencies = sorted(name for name in os.listdir(self.cfg.checkpointFolder)
                                 if name.startswith("emergency-"))
            for old in emergencies[:-3]:
                shutil.rmtree(os.path.join(self.cfg.checkpointFolder, old))
        except OSError as e:
            print(f"Learner: couldn't prune old emergency saves ({e!r})")

    # Moves a corrupt checkpoint folder out of checkpointDirs()'s view (non-digit
    # suffix), so it can't be picked again or collide with a future save at the
    # same timestep
    def quarantineCheckpoint(self, folder):
        target = folder + "-corrupt"
        n = 1
        while os.path.exists(target):
            target = f"{folder}-corrupt{n}"
            n += 1
        try:
            os.rename(folder, target)
            print(f" > Corrupt checkpoint moved to \"{target}\"")
        except OSError as e:
            print(f" > Checkpoint \"{folder}\" is corrupt and couldn't be moved ({e!r}), skipping it")

    def load(self):
        print(f'Loading most recent checkpoint in "{self.cfg.checkpointFolder}"...')
        saved = self.checkpointDirs()
        if not saved:
            if not self.cfg.renderMode:
                print(" > No checkpoints found, starting new model.")
            return
        # Newest first: a corrupt newest save is quarantined and the next-oldest
        # loads instead (counters restore from it, i.e. slightly earlier progress).
        # Model-config mismatches still raise: falling back to an older
        # architecture silently would be worse than failing
        for ts in reversed(saved):
            folder = os.path.join(self.cfg.checkpointFolder, str(ts))
            print(f' > Loading checkpoint "{folder}"...')
            # Both files are read fully before anything is applied, so a corrupt
            # checkpoint can't leave the learner half-restored
            try:
                # weights_only=False: these are this project's own checkpoints,
                # written by save() - torch's default (True since 2.6) would
                # quarantine valid saves the moment state() ever gains a
                # non-allowlisted object. cpu first, load_state_dict copies to the
                # model's device (and deserialization can't hit device OOM here)
                state = torch.load(os.path.join(folder, "models.pt"),
                                   map_location="cpu", weights_only=False)
            except torch.cuda.OutOfMemoryError:
                raise  # Transient - never quarantine a good checkpoint over it
            except (pickle.UnpicklingError, RuntimeError, EOFError, zipfile.BadZipFile) as e:
                # torch's corrupt-file signatures. The type and message go to the
                # log so a wrongly-quarantined checkpoint is diagnosable (quarantine
                # renames, it doesn't delete). IO errors (locked files etc.)
                # intentionally propagate uncaught instead of renaming good files
                print(f" > models.pt is unreadable ({type(e).__name__}: {e}), quarantining")
                self.quarantineCheckpoint(folder)
                continue
            try:
                with open(os.path.join(folder, "stats.json")) as f:
                    stats = json.load(f)
                totalTimesteps = stats["totalTimesteps"]
                totalIterations = stats["totalIterations"]
                runId = stats["runId"]
            except (json.JSONDecodeError, KeyError, FileNotFoundError):
                self.quarantineCheckpoint(folder)
                continue
            # Only applied once loadState succeeded: a config-mismatch raise here
            # leaves the counters untouched, i.e. a clean fresh start
            self.ppo.loadState(state)
            self.totalTimesteps = totalTimesteps
            self.totalIterations = totalIterations
            self.runId = runId
            # Saves from before runName was stored all used the default name
            self.runName = stats.get("runName", type(self.cfg).metricsRunName)
            self.loadedCheckpoint = True  # Suppresses the transferFrom distillation
            if self.returnStat and "returnStat" in stats:
                vars(self.returnStat).update(stats["returnStat"])
            if self.versions:
                self.versions.loadSkillState(stats)
            if self.rewardTuner and "rewardTuner" in stats:
                self.rewardTuner.loadState(stats["rewardTuner"])
            if self.entropyController and "entropyController" in stats:
                self.entropyController.loadState(stats["entropyController"])
            if self.klController and "klController" in stats:
                self.klController.loadState(stats["klController"])
            if self.earlyStop:
                self.savedEarlyStop = stats.get("earlyStop")  # Applied once the pool is rebuilt
            self._loadTeacherPull(stats)
            print(" > Done.")
            return
        if not self.cfg.renderMode:
            print(" > No loadable checkpoint found, starting new model.")
