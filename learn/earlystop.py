import math
import os
from dataclasses import dataclass


@dataclass
class EarlyStopConfig:
    # Saves and quits once the skill tracker's Bradley-Terry Elo (turns on the skill
    # tracker) hasn't improved for patienceSteps. An improvement is the live period
    # beating the best period, both read from the same latest fit, by more than
    # minDelta plus zScore standard errors of that gap. The Elo is self-play only:
    # it can't see gains against outside opponents while the agent stays even
    # with its own snapshots. To keep training a run that stopped, raise
    # patienceSteps or set resetOnStart for one launch - otherwise a resumed run
    # stops again after one iteration
    enabled: bool = False
    patienceSteps: int = 500_000_000  # Steps since the last confirmed improvement
    minDelta: float = 10.0            # The live Elo must beat the best period's by this...
    zScore: float = 2.0               # ...plus this many standard errors of the difference
    confirmReadings: int = 2          # Consecutive readings that must clear that bar
    warmupSteps: int = 0              # Never stop before this many total timesteps
    saveBest: bool = True             # Copy each confirmed best to <checkpointFolder>/best
    resetOnStart: bool = False        # Ignore the saved early-stop state on resume


class EarlyStopper:
    def __init__(self, cfg, bestFolder):
        self.cfg = cfg
        self.bestFolder = bestFolder
        self.reset()

    def reset(self):
        self.modes = {}  # mode -> {ema, best, bestSteps, lastRaw, streak}
        self.lastImprovementSteps = None
        # Transient, consumed by Learner.presentIteration and never saved
        self.bestDue = False
        self.stopDue = False
        self.bestInfo = ""

    def state(self):
        return {"modes": self.modes, "lastImprovementSteps": self.lastImprovementSteps}

    # Called after a resume. The node numbers refer to the skill history saved in
    # the same checkpoint
    def restore(self, saved, totalTimesteps):
        self.reset()
        if saved is None:
            if totalTimesteps > 0:
                print("EarlyStop: checkpoint has no early-stop state, starting a fresh window")
            return
        reason = None
        if self.cfg.resetOnStart:
            reason = "resetOnStart is set"
        elif any("bestNode" not in m for m in saved.get("modes", {}).values()):
            reason = "it was saved by the old online-Elo tracker"
        elif (saved.get("lastImprovementSteps") or 0) > totalTimesteps:
            reason = "its last improvement is newer than the loaded checkpoint"
        if reason:
            print(f"EarlyStop: resetting the no-improvement window ({reason})")
            return
        self.modes = saved.get("modes", {})
        self.lastImprovementSteps = saved.get("lastImprovementSteps")
        if self.lastImprovementSteps is not None:
            print(f"EarlyStop: restored, {totalTimesteps - self.lastImprovementSteps:,} steps "
                  f"since the last improvement (patience {self.cfg.patienceSteps:,})")

    def _improved(self, mode, m, node, rating, totalTimesteps, baseline):
        m.update(bestNode=node, best=rating, gain=0.0, bestSteps=totalTimesteps, streak=0)
        self.lastImprovementSteps = max(self.lastImprovementSteps or 0, totalTimesteps)
        # A baseline never overwrites an existing best/ (it may hold a real earlier
        # best from before a window reset)
        if self.cfg.saveBest and (not baseline or not os.path.isdir(self.bestFolder)):
            self.bestDue = True
            self.bestInfo = f"{mode} {rating:.2f} at step {totalTimesteps:,}"

    # Takes one reading per mode whose current period got new games
    def _read(self, versions, totalTimesteps):
        cfg = self.cfg
        node = versions.liveNode
        for mode, (ratings, cov) in versions.fits.items():
            games = versions.liveGames(mode)
            m = self.modes.get(mode)
            if games == 0 or (m is not None and m["seen"] == [node, games]):
                continue
            if m is None:
                self.modes[mode] = m = {"seen": [node, games]}
                self._improved(mode, m, node, float(ratings[node]), totalTimesteps, baseline=True)
                continue
            m["seen"] = [node, games]
            best = m["bestNode"]
            # The best period's rating moves with every refit, so it's re-read here
            m["best"] = float(ratings[best])
            m["gain"] = float(ratings[node] - ratings[best])
            error = math.sqrt(max(0.0, cov[node, node] + cov[best, best] - 2 * cov[node, best]))
            better = node != best and m["gain"] > cfg.minDelta + cfg.zScore * error
            m["streak"] = m["streak"] + 1 if better else 0
            if m["streak"] >= cfg.confirmReadings:
                self._improved(mode, m, node, float(ratings[node]), totalTimesteps, baseline=False)

    def onIteration(self, report, totalTimesteps, versions):
        cfg = self.cfg
        if any(key.startswith("Rating/") for key in report.data):  # A skill run just refitted
            self._read(versions, totalTimesteps)

        if self.lastImprovementSteps is None:
            return  # No reading yet: the clock hasn't started
        sinceBest = totalTimesteps - self.lastImprovementSteps
        report["EarlyStop/Steps Since Best"] = sinceBest
        for mode, m in self.modes.items():
            report[f"EarlyStop/{mode} Best"] = m["best"]
            report[f"EarlyStop/{mode} Gain"] = m["gain"]
        if totalTimesteps >= cfg.warmupSteps and sinceBest >= cfg.patienceSteps:
            self.stopDue = True

    def stopBanner(self, totalTimesteps):
        bests = ", ".join(f"{mode} {m['best']:.2f} at step {m['bestSteps']:,}" for mode, m in self.modes.items())
        lines = [f"EarlyStop: no Elo improvement for {totalTimesteps - self.lastImprovementSteps:,} steps "
                 f"(patience {self.cfg.patienceSteps:,}). Best: {bests}."]
        if self.cfg.saveBest:
            lines.append(f"Best model: \"{os.path.abspath(self.bestFolder)}\"")
        lines.append("Resuming with these settings stops again right away: raise "
                     "earlyStop.patienceSteps or set earlyStop.resetOnStart to keep training.")
        return "\n".join(["!" * 70] + lines + ["!" * 70])
