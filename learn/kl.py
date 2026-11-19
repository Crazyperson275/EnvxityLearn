import math
from dataclasses import dataclass


@dataclass
class KLControllerConfig:
    enabled: bool = False

    # Update-size KL to hold across iterations. Uses "Post-Update KL" (measured after the
    # optimizer step, so it is the real size of the update) and falls back to the
    # pre-step "Mean KL Divergence" if it is missing
    klTarget: float = 0.015

    # factor *= exp(rate * relErr), relErr = (target - kl) / target. Grows slowly, backs
    # off fast. No change while the smoothed KL is within klDeadband (relative) of the
    # target, and one iteration moves the factor by at most maxStep (log space)
    upRate: float = 0.05
    downRate: float = 0.15
    klDeadband: float = 0.25
    maxStep: float = 0.1
    klEma: float = 0.3  # Smoothing of the measured KL (weight of the newest iteration)

    # Bounds for the factor on top of the decay-scheduled learning rates
    minFactor: float = 0.25
    maxFactor: float = 3

    # Emergency brake: factor *= brakeFactor right away, and growth is held for
    # cooldownIters, when raw KL > klHardLimit * target, the clip fraction exceeds
    # clipLimit, or a step saw non-finite gradients
    klHardLimit: float = 3.0
    clipLimit: float = 0.3
    brakeFactor: float = 0.7
    cooldownIters: int = 5

    # Growth gates (shrinking is never blocked): the LR doesn't grow while the critic's
    # explained variance is more than evDrop under its slow average, or while entropy
    # is under the entropy controller's target/floor
    evDrop: float = 0.1
    evEma: float = 0.05


class KLController:
    def __init__(self, cfg):
        self.cfg = cfg
        self.factor = 1  # Multiplies the decay-scheduled learning rates
        self.klSmooth = None
        self.evSmooth = None
        self.cooldown = 0

    @staticmethod
    def _finite(x):
        return x is not None and math.isfinite(x)

    def onIteration(self, report):
        cfg = self.cfg
        kl = report.get("Post-Update KL", report.get("Mean KL Divergence"))
        clip = report.get("Post-Update Clip Fraction", report.get("SB3 Clip Fraction", 0))
        entropy = report.get("Post-Update Entropy", report.get("Policy Entropy"))
        ev = report.get("Explained Variance")
        entTarget = report.get("Entropy Target")
        nonFinite = report.get("Non-Finite Grad", 0) > 0

        klValid = self._finite(kl)
        if klValid:
            self.klSmooth = kl if self.klSmooth is None else cfg.klEma * kl + (1 - cfg.klEma) * self.klSmooth

        brake = nonFinite or (klValid and kl > cfg.klHardLimit * cfg.klTarget) or (self._finite(clip) and clip > cfg.clipLimit)

        if brake:
            self.factor *= cfg.brakeFactor
            self.cooldown = cfg.cooldownIters
        elif self.klSmooth is not None:
            relErr = (cfg.klTarget - self.klSmooth) / cfg.klTarget
            if abs(relErr) <= cfg.klDeadband:
                delta = 0.0
            else:
                delta = (cfg.upRate if relErr > 0 else cfg.downRate) * relErr
                delta = min(max(delta, -cfg.maxStep), cfg.maxStep)
            if delta > 0:
                evBad = (self._finite(ev) and self.evSmooth is not None and ev < self.evSmooth - cfg.evDrop)
                entBad = self._finite(entropy) and entTarget is not None and entropy < entTarget
                if self.cooldown > 0 or evBad or entBad:
                    delta = 0.0
            self.factor *= math.exp(delta)
            if self.cooldown > 0:
                self.cooldown -= 1

        if self._finite(ev):
            self.evSmooth = ev if self.evSmooth is None else cfg.evEma * ev + (1 - cfg.evEma) * self.evSmooth

        self.factor = min(max(self.factor, cfg.minFactor), cfg.maxFactor)
        report["KL LR Factor"] = self.factor
        report["KL Target"] = cfg.klTarget
        report["KL Smoothed"] = self.klSmooth if self.klSmooth is not None else 0.0
        report["LR Brake"] = 1.0 if brake else 0.0

    def state(self):
        # A fresh run always starts at factor 1, so only the factor is essential; the
        # rest keeps smoothing and cooldown continuous across a restart
        return {"factor": self.factor, "klSmooth": self.klSmooth, "evSmooth": self.evSmooth,
                "cooldown": self.cooldown}

    def loadState(self, state):
        self.factor = state["factor"]
        self.klSmooth = state.get("klSmooth")
        self.evSmooth = state.get("evSmooth")
        self.cooldown = state.get("cooldown", 0)
