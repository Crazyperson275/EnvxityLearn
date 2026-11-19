import math
from dataclasses import dataclass


@dataclass
class EntropyControllerConfig:
    enabled: bool = False

    # Target schedule: linear from targetStart to targetEnd over targetScheduleSteps
    # timesteps (targetEnd held afterwards). Targets are normalized entropy in [0, 1]
    targetStart: float = 0.65
    targetEnd: float = 0.2
    targetScheduleSteps: int = 2_000_000_000

    # Update rate for scale *= exp(rate * (target - entropy)), and scale bounds
    controllerLR: float = 0.05

    # floorMode: treat the target as a minimum instead of a setpoint. Above it the scale
    # decays by exp(-relaxRate) per iteration (a slow constant drift, not proportional)
    floorMode: bool = False
    relaxRate: float = 0.005
    minScale: float = 1e-4
    maxScale: float = 0.2


class EntropyController:
    def __init__(self, cfg, ppoCfg):
        self.cfg = cfg
        self.ppoCfg = ppoCfg
        self.scale = ppoCfg.entropyScale  # Starts from the configured entropy scale

    def onIteration(self, report, totalTimesteps):
        cfg = self.cfg
        progress = min(1.0, totalTimesteps / cfg.targetScheduleSteps)
        target = cfg.targetStart + (cfg.targetEnd - cfg.targetStart) * progress

        entropy = report["Policy Entropy"]
        if cfg.floorMode:
            # Target is a floor: below it the scale grows in proportion to the shortfall;
            # at/above it the scale just relaxes slowly (no push toward the target), so
            # entropy is free to sit anywhere above the floor
            if entropy < target:
                delta = cfg.controllerLR * (target - entropy)
            else:
                delta = -cfg.relaxRate
        else:
            # Below target -> scale grows (more exploration), above -> shrinks
            delta = cfg.controllerLR * (target - entropy)
        self.scale = min(max(self.scale * math.exp(delta), cfg.minScale), cfg.maxScale)
        self.ppoCfg.entropyScale = self.scale  # Live for PPO.learn() next iteration
        report["Entropy Scale"] = self.scale
        report["Entropy Target"] = target

    def state(self):
        # The schedule position derives from totalTimesteps, which stats.json already saves
        return {"scale": self.scale}

    def loadState(self, state):
        self.scale = state["scale"]
        self.ppoCfg.entropyScale = self.scale
