# Times one full training iteration phase by phase, mirroring main.py's config.
# Run: python tests/bench_iteration.py [numIterations]
import os
import sys
import time
import tempfile
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sim
from learn import Learner, LearnerConfig


numGames = 1000


def makeEnv(idx):
    env = sim.Env(sim.GameMode.soccar, playersPerTeam=1)
    env.rewards = [
        (sim.ZeroSumReward(sim.PossessionReward(stepInterval=2), 1, 1), 0.75),
    ]
    env.terminals = [sim.NoTouchCondition(15), sim.GoalScoreCondition()]
    env.obsBuilder = sim.AdvancedObs()
    env.actionParser = sim.LookupTableAction()
    env.mutator = sim.CombinedMutator([
        (sim.KickoffMutator(), 0.2),
        (sim.RandomMutator(True, True, False), 0.4),
        (sim.RandomMutator(True, True, True), 0.4)
    ])
    return env


def main():
    numIter = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    resume = sys.argv[2] if len(sys.argv) > 2 else ""

    cfg = LearnerConfig()
    cfg.numGames = numGames
    cfg.tickSkip = 8
    cfg.actionDelay = cfg.tickSkip - 1
    cfg.randomSeed = 42

    ts_itr = 100_000
    cfg.ppo.timestepsPerIteration = ts_itr
    cfg.ppo.batchSize = ts_itr
    cfg.ppo.miniBatchSize = 25_000
    cfg.ppo.epochs = 1

    cfg.tsPerSave = 10_000_000_000  # Never saves
    cfg.checkpointFolder = resume if resume else tempfile.mkdtemp(prefix="rlmind_bench_")

    cfg.ppo.entropyScale = 0.035
    cfg.ppo.gaeGamma = 0.99
    cfg.ppo.policyLR = 1e-4
    cfg.ppo.criticLR = 2e-4
    cfg.ppo.normalizeAdvantages = True

    cfg.ppo.sharedHead.layerSizes = [1024, 1024, 1024]
    cfg.ppo.policy.layerSizes = [1024, 512]
    cfg.ppo.critic.layerSizes = [1024, 1024]

    cfg.ppo.useTF32 = False
    cfg.ppo.useFP16 = True

    ent = cfg.entropyController
    ent.enabled = False

    cfg.skillTracker.enabled = True

    kl = cfg.klController
    kl.enabled = True
    kl.klTarget = 0.03

    cfg.transferFrom = ""
    cfg.pastOpponentChance = 0.1

    cfg.sendMetrics = False
    cfg.renderMode = False

    if os.environ.get("RLMIND_NO_STAGGER"):
        cfg.staggerFirstEpisodes = False
    overlap = not os.environ.get("RLMIND_NO_OVERLAP")
    cfg.overlapCollectAndLearn = overlap

    if os.environ.get("RLMIND_TEST_REFRESH"):
        # Forces a new policy version every iteration, so the overlapped mode's
        # collector-side opponent actor rebuild (CUDA graph capture mid-learn) runs
        cfg.tsPerVersion = 1

    learner = Learner(makeEnv, cfg)

    # Phase timers, summed per iteration then dumped
    timers = defaultdict(float)
    counts = defaultdict(int)

    def timed(name, fn):
        def wrapper(*args, **kwargs):
            t = time.perf_counter()
            out = fn(*args, **kwargs)
            timers[name] += time.perf_counter() - t
            counts[name] += 1
            return out
        return wrapper

    class EnvSetProxy:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __setattr__(self, name, val):
            if name == "_inner":
                super().__setattr__(name, val)
            else:
                setattr(self._inner, name, val)

        def reset(self):
            t = time.perf_counter()
            self._inner.reset()
            timers["envReset"] += time.perf_counter() - t

        def stepFirstHalf(self):
            t = time.perf_counter()
            self._inner.stepFirstHalf()
            timers["stepFirstHalf"] += time.perf_counter() - t

        def stepSecondHalf(self, actions):
            t = time.perf_counter()
            self._inner.stepSecondHalf(actions)
            timers["stepSecondHalf"] += time.perf_counter() - t

    envSetProxy = EnvSetProxy(learner.envSet)
    learner.envSet = envSetProxy
    learner.actor = timed("actor(total)", learner.actor)
    if learner.opponents is not None:
        for group in learner.opponents.groups:
            group.actor = timed("oppActor(total)", group.actor)
    extractSizes = []
    origTakeEpisodes = learner.takeEpisodes

    def takeEpisodesTimed():
        t = time.perf_counter()
        exp = origTakeEpisodes()
        timers["takeEpisodes"] += time.perf_counter() - t
        extractSizes.append(len(exp["actions"]))
        return exp

    learner.takeEpisodes = takeEpisodesTimed
    learner.ppo.valuesBatched = timed("valuesBatched", learner.ppo.valuesBatched)
    learner.ppo.learn = timed("ppoLearn", learner.ppo.learn)

    obsProp = envSetProxy.obs
    print(f"\nnumPlayers={learner.envSet.numPlayers} obsSize={learner.envSet.obsSize} "
          f"numActions={learner.envSet.numActions} overlap={overlap}\n")

    reports = []

    def dumpIteration(i, report, total):
        print(f"--- iteration {i}: total {total:.3f}s ---")
        for key in ("Collection Time", "Inference Time", "Env Step Time",
                    "Consumption Time", "GAE Time", "PPO Learn Time",
                    "Collected Timesteps", "Episode Length", "Overall Steps/Second"):
            if key in report.data:
                print(f"  {key}: {report.data[key]}")
        for name in sorted(timers):
            print(f"  [{name}] {timers[name]:.3f}s  x{counts[name]}")
        if extractSizes:
            # All extracted rows get trained: the last batch absorbs the remainder
            print(f"  [extracted/trained rows] {extractSizes[-1]}")
        print()

    if not overlap:
        for i in range(numIter):
            timers.clear()
            counts.clear()
            t = time.perf_counter()
            report, _ = learner.iteration()
            total = time.perf_counter() - t
            reports.append((report, total))
            dumpIteration(i, report, total)
    else:
        # Overlapped path: run the real start() loop, stop after numIter by capping
        # presentIteration; per-iteration total = wall time since the previous one
        done = [0]
        lastWall = [time.perf_counter()]
        origPresent = learner.presentIteration

        def presentLimited(report, prevTimesteps):
            origPresent(report, prevTimesteps)
            now = time.perf_counter()
            total = now - lastWall[0]
            lastWall[0] = now
            reports.append((report, total))
            dumpIteration(done[0], report, total)
            done[0] += 1
            timers.clear()  # collector-thread timers sum between presentations
            counts.clear()
            return done[0] >= numIter

        learner.presentIteration = presentLimited
        learner.start(None)

    # Phase summary over the last run
    print("=== last-iteration phase summary ===")
    for name in sorted(timers):
        print(f"{name:20s} {timers[name]:7.3f}s")

    # Cumulative steady-state throughput (skipping warmup iteration 0)
    if len(reports) > 1:
        steady = reports[1:]
        totalTime = sum(t for _, t in steady)
        trained = sum(extractSizes[1:])  # all extracted rows get trained
        taken = sum(r.data.get("Collected Timesteps", 0) for r, _ in steady)
        print(f"=== steady state over {len(steady)} iterations ===")
        print(f"trained {trained:,} rows in {totalTime:.2f}s = {trained / totalTime:,.0f} trained rows/s")
        print(f"taken   {taken:,} env steps ({taken / totalTime:,.0f}/s)")


if __name__ == "__main__":
    main()
