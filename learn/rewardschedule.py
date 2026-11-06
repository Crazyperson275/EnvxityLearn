# Linear reward weight schedules anchored to totalTimesteps:
# {rewardName: (startWeight, endWeight, endSteps)}.
# Stateless - current weights derive from the step counter, so restarts/resumes land
# on the right values with nothing to persist. Applied at iteration start, before
# collect(), so every iteration trains with the weights matching its timestep.
# The schedule's start weight REPLACES whatever makeEnv set, from step 0
class RewardScheduler:
    def __init__(self, schedules, envSet):
        self.envSet = envSet
        names = list(envSet.rewardNames)
        self.schedules = []  # (rewardIdx, name, startWeight, endWeight, endSteps)
        for name, (start, end, endSteps) in schedules.items():
            if endSteps <= 0:
                raise RuntimeError(f"rewardSchedules: '{name}' needs endSteps > 0")
            indices = [i for i, n in enumerate(names) if n == name]
            if not indices:
                raise RuntimeError(f"rewardSchedules: no reward named '{name}' (rewards: {names})")
            # Duplicate names (same reward class twice) all get scheduled
            self.schedules += [(idx, name, float(start), float(end), endSteps) for idx in indices]
        self.last = {}  # rewardIdx -> last pushed weight, skips redundant FFI calls

    def apply(self, totalTimesteps, report=None):
        for idx, name, start, end, endSteps in self.schedules:
            progress = min(1.0, max(0.0, totalTimesteps / endSteps))
            weight = start + (end - start) * progress
            if self.last.get(idx) != weight:
                self.envSet.setRewardWeight(idx, weight)
                self.last[idx] = weight
            if report is not None:
                report[f"Reward Weight/{name}"] = weight
