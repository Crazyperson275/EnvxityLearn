import faulthandler
import queue
import sys
import threading
import time
import traceback
from types import SimpleNamespace

import torch

from .metrics import Report
from .opponents import StaticPolicy
from .ppo import makeActorFor


# Overlap-mode teardown: warn this often while waiting for the collector thread,
# give up after this long (it's a daemon, the process can exit without it)
_OVERLAP_JOIN_WARN_S = 10
_OVERLAP_JOIN_GIVEUP_S = 60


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


# Learner's two-thread (overlapCollectAndLearn) training loop
class OverlapMixin:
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

                    # Reward weights apply while the collector is already gathering the next
                    # batch, so they're one iteration (~timestepsPerIteration) behind the
                    # schedule anchor - negligible against schedules spanning billions
                    self.applySchedules(report)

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
