import faulthandler
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

try:
	import msvcrt  # 'Q' to quit, Windows consoles only
except ImportError:
	msvcrt = None  # Linux (modal_app.py): quitting goes through Learner.quitEvent

import numpy as np
import torch

import sim
from .backup import Backups, pruneAutoBackups
from .checkpoint import CheckpointMixin
from .collect import CollectMixin
from .config import LearnerConfig
from .consume import ConsumeMixin, WelfordStat
from .distill import runDistillation
from .earlystop import EarlyStopper
from .entropy import EntropyController
from .exploiter import ExploiterPhase
from .kl import KLController
from .metrics import Report, Wandb, displayRows
from .opponents import PastOpponentManager
from .overlap import OverlapMixin
from .paths import projectFolder
from .ppo import PPO
from .render import RenderMixin
from .rewardschedule import RewardAutoTuner, RewardScheduler
from .versions import PolicyVersions
from .winpower import disableWindowsPowerThrottling


class Learner(CollectMixin, ConsumeMixin, OverlapMixin, CheckpointMixin, RenderMixin):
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

    # The step-anchored schedules of the iteration about to be consumed
    def applySchedules(self, report):
        self.ppo.applyLRDecay(self.totalTimesteps, report,
                              self.klController.factor if self.klController else 1)
        if self.rewardScheduler:
            self.rewardScheduler.apply(self.totalTimesteps, report)

    def iteration(self):
        report = Report()

        # Before collect/learn, so this iteration trains at the LR matching totalTimesteps
        self.applySchedules(report)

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

    # True while an exploiter phase runs: the live model is the exploiter, not main
    @property
    def exploiting(self):
        return self.exploiter is not None and self.exploiter.active
