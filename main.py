import sys

import numpy as np

import sim
from learn import Learner, LearnerConfig


numGames = 1000  # More games use more RAM


# Makes one game, gets called once for every game
def makeEnv(idx):
    env = sim.Env(sim.GameMode.soccar, playersPerTeam=1)
    env.rewards = [
        # bs
        (sim.AirReward(), 0.085),
        #(sim.FaceBallReward(), 0.05),

        #Ball
        #(sim.VelocityPlayerToBallReward(), 0.25),
        (sim.ZeroSumReward(sim.TouchBallReward(), 1, 1), 3),
        (sim.ZeroSumReward(sim.StrongTouchReward(), 1, 1), 40),
        (sim.ZeroSumReward(sim.AirTouchReward(), 1, 1), 170),
        (sim.ZeroSumReward(sim.PossessionReward(stepInterval=2), 1, 1), 0.75),

        #Movement
        #(sim.ZeroSumReward(sim.SaveBoostReward(), 1, 1), 0.2),
        #(sim.ZeroSumReward(sim.EnergyReward(), 1, 1), 1.5),
        #(sim.KickoffProximityReward(), 6),
        #(sim.WavedashReward(), 100),

        #Goal
        #(sim.VelocityBallToGoalReward(), 3.5 ),
        #(sim.GoalReward(), 250),
    ]

    env.terminals = [sim.NoTouchCondition(15), sim.GoalScoreCondition()]
    env.obsBuilder = sim.AdvancedObs()
    env.actionParser = sim.LookupTableAction()
    env.mutator = sim.CombinedMutator([
        (sim.KickoffMutator(), 0.5),
        (sim.RandomMutator(True, True, False), 0.5)
    ])
    return env


# Our metrics, the arrays are every player (or every game) at once
def stepCallback(envSet, report):
    stats = envSet.getStats()
    game = stats["game"]

    report.avg("Player/In Air Ratio", ~stats["onGround"])
    report.avg("Player/Ball Touch Ratio", stats["touched"])
    report.avg("Player/Demoed Ratio", stats["demoed"])

    vel = stats["vel"]
    report.avg("Player/Speed", np.linalg.norm(vel, axis=1))
    toBall = stats["ballPos"][game] - stats["pos"]
    dirToBall = toBall / np.linalg.norm(toBall, axis=1, keepdims=True)
    report.avg("Player/Speed Towards Ball", np.maximum(0, (vel * dirToBall).sum(axis=1)))

    report.avg("Player/Boost", stats["boost"])

    touched = stats["touched"]
    report.avg("Player/Touch Height", stats["ballPos"][game[touched], 2])

    scored = stats["goalScored"]
    report.avg("Game/Goal Speed", np.linalg.norm(stats["ballVel"][scored], axis=1))


def main():
    cfg = LearnerConfig()
    cfg.numGames = numGames
    cfg.tickSkip = 8
    cfg.actionDelay = cfg.tickSkip - 1
    cfg.randomSeed = -1

    ts_itr = 100_000

    cfg.ppo.timestepsPerIteration = ts_itr
    cfg.ppo.batchSize = ts_itr
    cfg.ppo.miniBatchSize = cfg.ppo.timestepsPerIteration // 2  # Lower this if too much VRAM is used
    cfg.ppo.epochs = 1

    # This is the scale for normalized entropy, it doesn't need changing if you add more actions
    # Starting point for the entropy controller below, it takes over from here
    cfg.ppo.entropyScale = 0.035
    cfg.ppo.gaeGamma = 0.995
    cfg.ppo.policyLR = 1e-4
    cfg.ppo.criticLR = 2e-4

    # Linear decay to 20% of the base LR over 15B steps (~44h at ~93k steps/s).
    # The last run's updates were very conservative (KL 0.004, clip frac 4%), so
    # the floor doesn't need to be lower; 20% keeps learning possible past the horizon
    cfg.ppo.lrDecaySteps = 15_000_000_000
    cfg.ppo.lrDecayFactor = 0.2

    # (adv - mean) / std per minibatch: decouples update size from reward drift.
    # Last run averaged |adv| = 0.23, this centers it to ~0.8 and mean-centers each batch
    cfg.ppo.normalizeAdvantages = True

    cfg.ppo.sharedHead.layerSizes = [512, 512, 512]  # Must leave blank if attention
    cfg.ppo.policy.layerSizes = [256, 256, 256]
    cfg.ppo.critic.layerSizes = [256, 256, 256]

    cfg.ppo.useTF32 = False
    cfg.ppo.useFP16 = True

    # Entropy controller: a fresh policy starts near uniform (~0.95), so 0.85 doesn't
    # fight the natural early decay. Anneals to 0.25 (committed, not greedy) over 10B
    # steps (~29h); the last run drifted to 0.54 by ~10B with a fixed scale and stayed
    # too random. Half the LR horizon, so exploration settles before LR gets small
    ent = cfg.entropyController
    ent.enabled = True
    ent.targetStart = 0.85
    ent.targetEnd = 0.25
    ent.targetScheduleSteps = 10_000_000_000
    ent.maxScale = 0.1  # Advantages are unit-variance now, above this the bonus swamps the gradient

    cfg.sendMetrics = True  # wandb
    cfg.renderMode = False
    cfg.vizRewards = cfg.renderMode
    cfg.ppo.deterministic = cfg.renderMode

    learner = Learner(makeEnv, cfg)
    learner.start(stepCallback)


if __name__ == "__main__":
    main()
