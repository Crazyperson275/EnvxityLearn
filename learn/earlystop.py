import json
import os
import re
from dataclasses import dataclass


@dataclass
class EarlyStopConfig:
    # Saves and quits once the skill tracker's Elo (Rating/<mode>, turns on the
    # skill tracker) hasn't improved for patienceSteps. The Elo is self-play only:
    # it can't see gains against outside opponents while the agent stays even
    # with its own snapshots. To keep training a run that stopped, raise
    # patienceSteps or set resetOnStart for one launch - otherwise a resumed run
    # stops again after one iteration
    enabled: bool = False
    patienceSteps: int = 500_000_000  # Steps since the last confirmed improvement
    minDelta: float = 10.0            # A mode's smoothed Elo must beat its best by this (~1 reading's noise)
    emaAlpha: float = 0.2             # Weight of each new reading in the smoothed Elo
    confirmReadings: int = 2          # Consecutive readings that must clear best + minDelta
    warmupSteps: int = 0              # Never stop before this many total timesteps
    saveBest: bool = True             # Copy each confirmed best to <checkpointFolder>/best
    resetOnStart: bool = False        # Ignore the saved early-stop state on resume


RATING_KEY = re.compile(r"^Rating/(\d+v\d+)$")


# JSON-normalized identity of the Elo scale: the regular pool versions' ratings plus
# the live ratings. A resume only keeps the early-stop window when the rebuilt pool
# matches the one saved with the checkpoint (otherwise the live rating re-settles
# against a different pool and readings jump)
def poolFingerprint(versions):
    pool = sorted([v["timesteps"], sorted(v["ratings"].items())]
                  for v in versions.versions if not v.get("external"))
    return json.loads(json.dumps({"pool": pool, "live": sorted(versions.curRatings.items())}))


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

    def state(self, fingerprint):
        return {"modes": self.modes, "lastImprovementSteps": self.lastImprovementSteps,
                "poolFingerprint": fingerprint}

    # Called once the pool is rebuilt after a resume (or with saved=None on fresh runs)
    def restore(self, saved, fingerprint, totalTimesteps):
        self.reset()
        if saved is None:
            if totalTimesteps > 0:
                print("EarlyStop: checkpoint has no early-stop state, starting a fresh window")
            return
        reason = None
        if self.cfg.resetOnStart:
            reason = "resetOnStart is set"
        elif saved.get("poolFingerprint") != fingerprint:
            reason = "the rebuilt version pool doesn't match the one saved with this checkpoint"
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

    def _improved(self, mode, m, totalTimesteps, baseline):
        m["best"] = m["ema"]
        m["bestSteps"] = totalTimesteps
        m["streak"] = 0
        self.lastImprovementSteps = max(self.lastImprovementSteps or 0, totalTimesteps)
        # A baseline never overwrites an existing best/ (it may hold a real earlier
        # best from before a window reset)
        if self.cfg.saveBest and (not baseline or not os.path.isdir(self.bestFolder)):
            self.bestDue = True
            self.bestInfo = f"{mode} {m['best']:.2f} at step {totalTimesteps:,}"

    def onIteration(self, report, totalTimesteps):
        cfg = self.cfg
        for key, raw in list(report.data.items()):
            match = RATING_KEY.match(key)
            if not match:
                continue
            mode, raw = match.group(1), float(raw)
            m = self.modes.get(mode)
            if m is None:
                self.modes[mode] = m = {"ema": raw, "best": raw, "bestSteps": totalTimesteps,
                                        "lastRaw": raw, "streak": 0}
                self._improved(mode, m, totalTimesteps, baseline=True)
                continue
            if raw == m["lastRaw"]:
                continue  # Zero-goal skill run: re-emitted the unchanged rating
            m["lastRaw"] = raw
            m["ema"] += cfg.emaAlpha * (raw - m["ema"])
            m["streak"] = m["streak"] + 1 if m["ema"] > m["best"] + cfg.minDelta else 0
            if m["streak"] >= cfg.confirmReadings:
                self._improved(mode, m, totalTimesteps, baseline=False)

        if self.lastImprovementSteps is None:
            return  # No reading yet: the clock hasn't started
        sinceBest = totalTimesteps - self.lastImprovementSteps
        report["EarlyStop/Steps Since Best"] = sinceBest
        for mode, m in self.modes.items():
            report[f"EarlyStop/{mode} Smoothed"] = m["ema"]
            report[f"EarlyStop/{mode} Best"] = m["best"]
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
