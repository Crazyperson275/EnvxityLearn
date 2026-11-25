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

    # floorMode: treat the target as a minimum instead of a setpoint. Entropy more than
    # relaxMargin above the floor decays the scale by exp(-relaxRate) per iteration (a
    # slow constant drift, so a scale that was pushed up can't ratchet there forever);
    # inside the margin band the scale holds still, so it doesn't sawtooth around the floor
    floorMode: bool = False
    relaxRate: float = 0.0003
    relaxMargin: float = 0.03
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
            # well above it the scale relaxes slowly, in between it holds (no push toward
            # the target), so entropy is free to sit anywhere above the floor
            if entropy < target:
                delta = cfg.controllerLR * (target - entropy)
            elif entropy > target + cfg.relaxMargin:
                delta = -cfg.relaxRate
            else:
                delta = 0.0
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
