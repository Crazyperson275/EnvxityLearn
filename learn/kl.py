import math
from dataclasses import dataclass


@dataclass
class KLControllerConfig:
    enabled: bool = False

    # Mean KL Divergence to hold across iterations. 0.01 is the classic PPO
    # rule-of-thumb update size; at fixed LR this run measured 0.002-0.004,
    # i.e. updates have been too timid to reach it
    klTarget: float = 0.01

    # Update rate for factor *= exp(rate * (target - kl) / target), and bounds for
    # the factor. The relative error makes the rate independent of the target's scale
    controllerLR: float = 0.05
    minFactor: float = 0.25
    maxFactor: float = 3


class KLController:
    def __init__(self, cfg):
        self.cfg = cfg
        self.factor = 1  # Multiplies the decay-scheduled learning rates

    def onIteration(self, report):
        cfg = self.cfg
        # KL under target -> updates too timid -> LR grows; over -> shrinks
        relErr = (cfg.klTarget - report["Mean KL Divergence"]) / cfg.klTarget
        self.factor = min(max(self.factor * math.exp(cfg.controllerLR * relErr), cfg.minFactor), cfg.maxFactor)
        report["KL LR Factor"] = self.factor
        report["KL Target"] = cfg.klTarget

    def state(self):
        # A fresh run always starts at factor 1, so only the factor needs saving
        return {"factor": self.factor}

    def loadState(self, state):
        self.factor = state["factor"]
