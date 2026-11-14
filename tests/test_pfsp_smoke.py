# End-to-end PFSP smoke test: full Learner loop (real sim, real PPO) in a temp
# checkpoint folder, versions saved every iteration so PFSP re-picks constantly.
# Verifies multi-opponent deployment, win-rate recording, persistence and resume.
# Run: python tests/test_pfsp_smoke.py [numIterations] [pfspEnabled 0/1]
#      RLMIND_PFSP_OVERLAP=1 runs the overlapped collector/learn path instead
import json
import os
import shutil
import sys
import tempfile
from glob import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sim
from learn import Learner, LearnerConfig
from learn.learner import displayRows

numIter = int(sys.argv[1]) if len(sys.argv) > 1 else 10
pfspEnabled = (sys.argv[2] if len(sys.argv) > 2 else "1") == "1"


def makeEnv(idx):
    env = sim.Env(sim.GameMode.soccar, playersPerTeam=1)
    env.rewards = [
        (sim.ZeroSumReward(sim.PossessionReward(stepInterval=2), 1, 1), 0.75),
    ]
    env.terminals = [sim.NoTouchCondition(15), sim.GoalScoreCondition()]
    env.obsBuilder = sim.AdvancedObs()
    env.actionParser = sim.LookupTableAction()
    # Kickoff-heavy so ball-in-goal terminals actually happen with random policies
    env.mutator = sim.CombinedMutator([
        (sim.KickoffMutator(), 0.7),
        (sim.RandomMutator(True, True, False), 0.3),
    ])
    return env


def buildCfg(folder):
    cfg = LearnerConfig()
    cfg.numGames = 100
    cfg.tickSkip = 8
    cfg.actionDelay = cfg.tickSkip - 1
    cfg.randomSeed = 42
    cfg.ppo.timestepsPerIteration = 25_000
    cfg.ppo.batchSize = 25_000
    cfg.ppo.miniBatchSize = 5_000
    cfg.ppo.epochs = 1
    cfg.checkpointFolder = folder
    cfg.tsPerSave = 10_000_000_000  # saved manually at the end
    cfg.tsPerVersion = 1  # a version every iteration: PFSP re-picks constantly
    cfg.pastOpponentChance = 0.25
    cfg.pfsp.enabled = pfspEnabled
    cfg.pfsp.reselectEvery = 1
    cfg.overlapCollectAndLearn = bool(os.environ.get("RLMIND_PFSP_OVERLAP"))
    cfg.sendMetrics = False
    return cfg


def main():
    folder = tempfile.mkdtemp(prefix="rlmind_pfsp_")
    learner = Learner(makeEnv, buildCfg(folder))

    sawWinRate = sawRepick = sawMulti = False
    origRefresh = learner.opponents.refresh

    def refreshWatching(report=None):
        nonlocal sawWinRate, sawRepick, sawMulti
        before = {g.id for g in learner.opponents.groups}
        origRefresh(report)
        after = {g.id for g in learner.opponents.groups}
        sawRepick |= bool(before) and after != before
        if report is not None:
            sawWinRate |= "Opponent Win Rate" in report.data
            sawMulti |= "+" in str(report.data.get("Opponent Versions", ""))

    learner.opponents.refresh = refreshWatching
    winRateReports = multiReports = 0

    if os.environ.get("RLMIND_PFSP_OVERLAP"):
        done = [0]

        def presentLimited(report, prevTimesteps):
            nonlocal winRateReports, multiReports
            winRateReports += "Opponent Win Rate" in report.data
            multiReports += "+" in str(report.data.get("Opponent Versions", ""))
            report.display(displayRows)  # exercises the real console table path
            done[0] += 1
            return done[0] >= numIter

        learner.presentIteration = presentLimited
        learner.start(None)
    else:
        for i in range(numIter):
            report, _ = learner.iteration()
            winRateReports += "Opponent Win Rate" in report.data
            multiReports += "+" in str(report.data.get("Opponent Versions", ""))
            if i == numIter - 1:
                print(f"last report: Opponent Versions={report.data.get('Opponent Versions')} "
                      f"Opponent Win Rate={report.data.get('Opponent Win Rate')}")
                # The real console table (presentIteration renders this): string rows
                # like "Opponent Versions" must display instead of crashing numToStr
                report.display(displayRows)

    learner.save()

    # Persisted win-rate state on disk
    stats = []
    for path in glob(os.path.join(folder, "policy_versions", "*", "stats.json")):
        with open(path) as f:
            stats.append(json.load(f))
    measured = [s for s in stats if s.get("winRate") is not None]

    # Resume: a fresh Learner over the same folder must pick the state back up
    learner2 = Learner(makeEnv, buildCfg(folder))
    learner2.load()
    restored = [v for v in learner2.versions.versions if v["winRate"] is not None]

    print("\n=== PFSP smoke results ===")
    print(f"versions on disk: {len(stats)}, with measured win rate: {len(measured)}")
    for s in measured[:5]:
        print(f"  winRate={s['winRate']:.3f} games={s['games']}")
    print(f"re-picked a different version set at least once: {sawRepick}")
    print(f"multiple distinct versions deployed per iteration: {sawMulti} ({multiReports}x)")
    print(f"win-rate row appeared in reports: {winRateReports}x")
    print(f"win-rate state survived save/load: {len(restored)} versions")
    ok = len(measured) > 0 and sawRepick and len(restored) == len(measured)
    if pfspEnabled:
        ok = ok and sawWinRate and sawMulti
    shutil.rmtree(folder, ignore_errors=True)
    print("PASS" if ok else "INCOMPLETE - see above")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
