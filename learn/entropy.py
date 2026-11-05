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

        # Below target -> scale grows (more exploration), above -> shrinks
        self.scale = min(max(self.scale * math.exp(cfg.controllerLR * (target - report["Policy Entropy"])),
                             cfg.minScale), cfg.maxScale)
        self.ppoCfg.entropyScale = self.scale  # Live for PPO.learn() next iteration
        report["Entropy Scale"] = self.scale
        report["Entropy Target"] = target

    def state(self):
        # The schedule position derives from totalTimesteps, which stats.json already saves
        return {"scale": self.scale}

    def loadState(self, state):
        self.scale = state["scale"]
        self.ppoCfg.entropyScale = self.scale
