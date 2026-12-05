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


# Auto-tuned reward weights: {rewardName: (budget, minWeight, maxWeight)}.
# weight follows budget / rate, where rate is the smoothed unweighted reward per player
# step. So the reward pays about `budget` per step: the weight climbs (up to maxWeight)
# while the behaviour is rare and falls (down to minWeight) as the bot does it more,
# which is what stops it being farmed
class RewardAutoTuner:
    SMOOTHING = 0.05  # EMA share of each new iteration's rate
    # The bot reacts to a new weight over a hundred or more iterations, so the weight has to
    # move far slower than that, or the two chase each other in a sine wave
    GAIN = 0.003      # Share of the (log) gap to the target closed per iteration
    MAX_STEP = 1.002  # Largest weight change factor per iteration

    def __init__(self, tunes, envSet, startWeights, scheduled=()):
        self.envSet = envSet
        names = list(envSet.rewardNames)
        self.tunes = {}  # name -> (indices, budget, minWeight, maxWeight)
        self.weight, self.ema = {}, {}
        for name, (budget, low, high) in tunes.items():
            indices = [i for i, n in enumerate(names) if n == name]
            if not indices:
                raise RuntimeError(f"rewardAutoTune: no reward named '{name}' (rewards: {names})")
            if name in scheduled:
                raise RuntimeError(f"rewardAutoTune: '{name}' is also in rewardSchedules, pick one")
            if not (budget > 0 and 0 < low <= high):
                raise RuntimeError(f"rewardAutoTune: '{name}' needs budget > 0 and 0 < minWeight <= maxWeight")
            self.tunes[name] = (indices, budget, low, high)
            self._set(name, startWeights[indices[0]])
            # Starts as if the current weight were already right, so noise can't jerk it
            self.ema[name] = budget / self.weight[name]

    def _set(self, name, weight):
        indices, _, low, high = self.tunes[name]
        self.weight[name] = float(min(max(weight, low), high))
        for idx in indices:
            self.envSet.setRewardWeight(idx, self.weight[name])

    # One env step's getLastRewards() (games x rewards) -> summed rate per tuned reward
    def sample(self, lastRewards):
        return [float(lastRewards[:, t[0]].mean()) for t in self.tunes.values()]

    # Called by collect() with the summed samples of its numSteps steps
    def record(self, report, sums, numSteps):
        for name, total in zip(self.tunes, sums):
            report[f"Reward Tune/{name} Rate"] = float(total) / numSteps

    def onIteration(self, report):
        for name, (_, budget, _, _) in self.tunes.items():
            rate = report[f"Reward Tune/{name} Rate"]
            self.ema[name] += self.SMOOTHING * (rate - self.ema[name])
            target = budget / max(self.ema[name], 1e-12)
            old = self.weight[name]
            step = (target / old) ** self.GAIN
            self._set(name, old * min(max(step, 1 / self.MAX_STEP), self.MAX_STEP))
            report[f"Reward Weight/{name}"] = self.weight[name]

    # {rewardIdx: weight}, like RewardScheduler.last
    def indexWeights(self):
        return {i: self.weight[name] for name, t in self.tunes.items() for i in t[0]}

    def state(self):
        return {name: {"weight": self.weight[name], "ema": self.ema[name]} for name in self.tunes}

    def loadState(self, state):
        for name, saved in state.items():
            if name in self.tunes:
                self._set(name, saved["weight"])
                self.ema[name] = saved["ema"]
