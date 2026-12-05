import math
import time
import traceback

import numpy as np
import torch

import sim
from .distill import TRANSFER_PULL_FREE_WEIGHT, TeacherPull, loadTeacherFor, transferPullWeightAt, upload
from .paths import findTeacherPath
from .ppo import GRAPH_CAPTURE_LOCK, PhaseTimer


# Stages a numpy array on the device through pinned memory when one exists (CUDA):
# pageable .to(dev) blocks the learner thread, pinned copies run asynchronously.
# pin_memory() needs a CUDA backend, so on CPU it's skipped - a plain .to() there
# is already just a memcpy
def pinUpload(arr, dev):
    t = torch.from_numpy(arr)
    return (t.pin_memory() if dev.type == "cuda" else t).to(dev, non_blocking=True)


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


# Learner's consumption side: value pass, GAE, the PPO update and the teacher pull it uses
class ConsumeMixin:
    # The consumption half of an iteration: value pass, uploads, GAE and the PPO
    # update. Runs on the learner thread; safe to call while a collector thread
    # gathers the next batch (all shared GPU state is either read-only here or
    # only written here)
    def consume(self, exp, report):
        cfg = self.cfg
        dev = self.device
        consumeStart = time.perf_counter()
        timer = PhaseTimer(dev, self.overlapped)  # Throttled in overlap mode, see PhaseTimer

        tObs = upload(dev, exp["obs"])
        timer.mark("Obs Upload")
        valuesGPU = self.ppo.valuesBatched(tObs)  # Queued on the main stream, runs while we upload below
        timer.mark("Value Pass")

        # Upload the learn inputs that don't depend on the values (GAE's advantages do)
        # on a side stream, so the copies overlap the value pass instead of running after it
        copyStream = self.copyStream
        if copyStream is not None:
            with torch.cuda.stream(copyStream):
                tMasks = upload(dev, exp["masks"]).bool()
                tActions = upload(dev, exp["actions"]).long()
                tLogProbs = upload(dev, exp["logProbs"])
                tTruncObs = torch.from_numpy(exp["truncNextObs"]).to(dev)

            # Everything below (truncated value pass, learn) runs on the main stream,
            # so order it after the uploads and mark the tensors for the allocator
            mainStream = torch.cuda.current_stream()
            mainStream.wait_stream(copyStream)
            for tensor in (tMasks, tActions, tLogProbs, tTruncObs):
                tensor.record_stream(mainStream)
        else:
            tMasks = upload(dev, exp["masks"]).bool()
            tActions = upload(dev, exp["actions"]).long()
            tLogProbs = upload(dev, exp["logProbs"])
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
            teacher, adapter, _ = loadTeacherFor(self.envSet, path, self.device, context="Teacher pull")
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
