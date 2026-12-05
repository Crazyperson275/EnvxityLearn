# The training config. Edit this file and run "python main.py"; there is no CLI or config file.
#
#   makeEnv       rewards, terminals, obs, actions, mutators (called once per game)
#   stepCallback  custom metrics
#   configure*    hyperparameters and features, one function per topic
import numpy as np

import sim
from learn import Learner, LearnerConfig


numGames = 1024  # More games use more RAM


# ---- Environment ----

# Makes one game, gets called once for every game
def makeEnv(idx):
    env = sim.Env(sim.GameMode.soccar, playersPerTeam=1)
    env.rewards = [
        # bs
        #(sim.AirReward(), 0.085),
        #(sim.FaceBallReward(), 0.05),

        #Ball
        #(sim.VelocityPlayerToBallReward(), 1),
        #(sim.ZeroSumReward(sim.TouchBallReward(), 1, 1), 3),
        #(sim.ZeroSumReward(sim.StrongTouchReward(), 1, 1), 50),
        #(sim.ZeroSumReward(sim.AirTouchReward(), 1, 1), 60),
        (sim.ZeroSumReward(sim.PossessionReward(stepInterval=2), 0, 1), 0.25),
        #(sim.ZeroSumReward(sim.AerialDistanceReward(0, 125, minSeparation=0.0), 1, 1), 1),

        #Movement
        #(sim.ZeroSumReward(sim.SaveBoostReward(), 1, 1), 0.2),
        #(sim.ZeroSumReward(sim.EnergyReward(), 1, 1), 1.5),
        #(sim.KickoffProximityReward(), 6),
        #(sim.WalldashReward(), 2),
        #(sim.WavedashReward(), 4),
        (sim.ChainDashReward(window = 0.8), 20),

        #demo
        #(sim.ZeroSumReward(sim.DemoReward(), 1, 1), 150),
        #(sim.ZeroSumReward(sim.BumpReward(), 1, 1), 50),

        #Goal
        #(sim.VelocityBallToGoalReward(), 3.5 ),
        (sim.GoalReward(), 250),
    ]

    env.terminals = [sim.NoTouchCondition(10), sim.GoalScoreCondition()]
    # attention=True: query + tokens for cfg.ppo.attention; ballPred adds one token with 5 predicted ball samples (0.25-2s)
    env.obsBuilder = sim.EnvixityOBSPadded(maxPlayers=3, ballPred=True, attention=True)
    env.actionParser = sim.LookupTableAction()
    env.mutator = sim.CombinedMutator([
        (sim.KickoffMutator(), 0.3),
        (sim.RandomMutator(True, True, False), 0.4),
        (sim.RandomMutator(True, True, True), 0.3)

    ])
    return env


# ---- Metrics ----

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


# ---- Settings ----

# Stepping, saving, logging and watching
def configureRun(cfg):
    cfg.numGames = numGames
    cfg.tickSkip = 4
    cfg.actionDelay = cfg.tickSkip - 1
    cfg.randomSeed = -1

    cfg.overlapCollectAndLearn = True
    # Windows: keep full CPU speed while the window is minimized or unfocused (uses
    # more power, and competes harder with other programs)
    cfg.disablePowerThrottling = True

    cfg.tsPerSave = 10_000_000
    cfg.checkpointsToKeep = 10

    # 'B' while training backs up the model, all settings, the rewards and this file to
    # cfg.backupFolder. tsPerBackup > 0 also does it every that many steps, keeping the
    # newest backupsToKeep of those (one is ~1GB with a full version pool)
    cfg.backupFolder = "backups"
    cfg.tsPerBackup = 1_000_000_000
    cfg.backupsToKeep = 5

    cfg.sendMetrics = True  # wandb
    # wandb run name. Change it (e.g. "rlmind-run-2") to start a new wandb run with clean
    # graphs; the model carries on from its checkpoint
    cfg.metricsRunName = "cata3 1s attn"

    # True: play the newest save into RocketSimVis instead of training
    cfg.renderMode = False
    cfg.renderTimeScale = 1.5
    cfg.vizRewards = cfg.renderMode
    cfg.ppo.deterministic = cfg.renderMode


# PPO, the networks and the optimizer
def configurePPO(cfg):
    tsPerIteration = 100_000
    cfg.ppo.timestepsPerIteration = tsPerIteration
    cfg.ppo.batchSize = tsPerIteration
    cfg.ppo.miniBatchSize = 25_000  # Micro-batch per forward/backward (grads accumulate up to batchSize); lower if too much VRAM is used
    cfg.ppo.epochs = 1
    # Samples for the Post-Update KL/Clip/Entropy metrics (default 100k); only the
    # KL controller needs them (off below), so 25k just saves forward time
    cfg.ppo.klEvalSamples = 25_000

    cfg.ppo.policyLR = 1.5e-4
    cfg.ppo.criticLR = 1.5e-4
    # Normalized entropy scale (independent of the action count). Only the starting
    # point: the entropy controller (configureControllers) takes over from here
    cfg.ppo.entropyScale = 0.035
    # Gamma ramps linearly from gaeGamma to gammaEnd over gammaSteps total steps, then
    # holds. Shows as "GAE Gamma" in the printout and wandb
    cfg.ppo.gaeGamma = 0.99
    cfg.ppo.gammaEnd = 0.99885
    cfg.ppo.gammaSteps = 20_000_000_000
    cfg.ppo.normalizeAdvantages = True  # (adv - mean) / std per minibatch

    # Attention encoder (learn/ppo.py AttentionEncoder): the self query attends to the ball,
    # ball prediction and car tokens; policy/critic layers below run on its output
    cfg.ppo.attention = True
    cfg.ppo.attentionSize = 128
    cfg.ppo.attentionHeads = 4
    cfg.ppo.attentionBlocks = 2
    # sharedHead [] = policy and critic each get their own encoder; non-empty = one
    # encoder into shared layers feeding both. Changing sizes needs a fresh checkpoint folder
    cfg.ppo.sharedHead.layerSizes = [1024, 1024, 512]
    cfg.ppo.policy.layerSizes = [512, 512]
    cfg.ppo.critic.layerSizes = [512, 512]

    # Optimizer per model. "muon" (learn/muon.py) puts the hidden matrices on Muon and
    # keeps the input layer, output heads, biases and LayerNorm on Adam. The Muon step
    # is RMS-matched to Adam, so the LRs above carry over; muonLRScale scales the Muon
    # half only (sweep 1, 2, 4; in short smoke runs against Adam, 1.0 lagged on
    # explained variance and 2.0 matched it). The muon* settings only matter with "muon"
    for modelCfg in (cfg.ppo.sharedHead, cfg.ppo.policy, cfg.ppo.critic):
        modelCfg.optim = "adamw"
    cfg.ppo.muonLRScale = 1.0
    cfg.ppo.muonMomentum = 0.95
    cfg.ppo.muonWeightDecay = 0

    cfg.ppo.useTF32 = False
    cfg.ppo.useFP16 = True


# Entropy, skill tracking, early stop and the KL-targeted LR
def configureControllers(cfg):
    # Keeps normalized entropy above the target (floorMode: only pushes when below it,
    # otherwise the scale slowly relaxes). To anneal the floor, set targetEnd lower than
    # targetStart (over targetScheduleSteps)
    ent = cfg.entropyController
    ent.enabled = True
    ent.floorMode = True
    ent.targetStart = 0.5
    ent.targetEnd = 0.5

    cfg.skillTracker.enabled = True

    # Saves and quits once the skill tracker's Bradley-Terry Elo hasn't beaten its best
    # period by minDelta (plus zScore standard errors) for patienceSteps. Each new best
    # is copied to <checkpointFolder>/best. A stopped run stops again on resume: raise
    # patienceSteps or set resetOnStart
    cfg.earlyStop.enabled = True
    cfg.earlyStop.patienceSteps = 10_000_000_000
    cfg.earlyStop.minDelta = 10.0

    # Holds "Post-Update KL" near klTarget by scaling the LR within [0.25, 3] of the
    # configured one, braking on KL/clip spikes (see learn/kl.py)
    kl = cfg.klController
    kl.enabled = False
    kl.klTarget = 0.015


# Transfer learning from an older model. Ignored when resuming a checkpoint
def configureTransfer(cfg):
    # The model at this path becomes a frozen teacher and the fresh model is distilled
    # from it first, so the architectures may differ (resized layers, MLP <-> attention).
    # Another team size works too: the teacher sees itself + the opponent nearest the
    # ball. A flat envixityobspadded:1 teacher (maxPlayers=3) works in this attention env
    #cfg.transferFrom = r"out/build/x64-RelWithDebInfo/other models/1s 18.5b"
    cfg.transferDistillSteps = 20_000_000          # total env steps of distillation
    cfg.transferDistillPhaseSteps = 500_000       # steps per phase (budget/this = phase count)
    cfg.transferDistillEpochs = 2
    cfg.transferDistillLR = 2e-4
    cfg.transferDistillStudentActPortion = 0.25   # last portion: student acts, teacher labels

    # Teacher pull: after distillation every learn step adds a KL-toward-teacher term.
    #   end weight == start weight: constant pull (transferPullSteps ignored)
    #   end weight <  start weight: linear fade over transferPullSteps, then held
    #                               (the teacher is freed once a 0 end weight is reached)
    # Compare "Teacher Pull Loss" with "Policy Loss"/"Policy Entropy": lower the weights
    # if the pull dominates, raise them if the model drifts off the teacher too fast. A
    # permanent pull also suppresses KL, so lower klTarget if the KL controller pins high
    cfg.transferPullWeight = .2
    cfg.transferPullEndWeight = 0
    cfg.transferPullSteps = 3_000_000_000           # fade length (only used when end < start)


# Who the agent plays against besides its live self
def configureLeague(cfg):
    # This fraction of games has orange played by saved versions (blue still trains), so
    # trained steps per iteration drop by about half the fraction
    cfg.pastOpponentChance = 0.1
    cfg.tsPerVersion = 50_000_000
    cfg.maxOldVersions = 32
    # Full pool: drop the version the agent beats most (not the oldest)
    cfg.evictBeatenVersions = True
    cfg.evictMinGames = 400

    # PFSP: versions are sampled by priority from the agent's win rate against them, so
    # competitive ones dominate the rotation and beaten ones fade out (see PFSPConfig)
    cfg.pfsp.enabled = True
    cfg.pfsp.numOpponents = 4

    # External opponents: other trained models (other runs, architectures or team sizes)
    # added to the same pool. Paths point at a models.pt or its checkpoint folder
    # (relative = project folder); use frozen checkpoints, not one a run is still writing.
    # GalactusV2 (learn/galactus.py) plays from its own obs at tick skip 8, only the .lt
    # weights in its folder are read
    #cfg.externalOpponents = [r"GalactusV2/rlbot"]
    #cfg.externalOpponents = [r"out/build/x64-RelWithDebInfo/other models/1s 18.5b", r"GalactusV2/rlbot"]
    cfg.galactusDeterministic = True  # False samples its actions instead
    # Minimum share of the opponent draws reserved for externals, so they stay in the
    # rotation once beaten. 0 = none reserved
    cfg.pfsp.externalFloor = 0.0

    # Main exploiter phases (AlphaStar, learn/exploiter.py): every everySteps the main run
    # pauses and a copy of the model trains as blue in every game against a frozen main,
    # until targetWinRate (after minSteps) or maxSteps; timeouts count as half a win. Good
    # ones are saved to <checkpointFolder>/exploiters/ and join the past-opponent pool,
    # then the main state is restored exactly. 'Q' mid-phase saves progress for a resume.
    # Wandb: Exploiter/ keys; every finished phase is logged to exploiters/phases.jsonl
    cfg.exploiter.enabled = False
    cfg.exploiter.everySteps = 5_000_000_000
    cfg.exploiter.minSteps = 500_000_000
    cfg.exploiter.maxSteps = 1_500_000_000
    cfg.exploiter.targetWinRate = 0.7
    cfg.exploiter.publishMinWinRate = 0.6  # A timed-out exploiter below this is dropped
    cfg.exploiter.maxInPool = 8  # Published exploiters kept in the pool (the most-beaten one retires)
    cfg.exploiter.retireWinRate = 0.75  # An exploiter the main agent beats this often leaves the pool
    # Share of the past-opponent games reserved for exploiters: exploiterFloor while any
    # is unbeaten, exploiterCheckShare once all are beaten. Where the share is 0 they
    # join the regular draw instead
    cfg.pfsp.exploiterFloor = 0.0
    cfg.pfsp.exploiterCheckShare = 0.03


# Changing reward weights during the run (starting weights are in makeEnv)
def configureRewardWeights(cfg):
    # Schedules: {name: (start, end, endSteps)}, linear from step 0, then held
    cfg.rewardSchedules = {
        #"AerialDistanceReward": (1, 0, 5_000_000_000),   # fade the shaping out
        #"PossessionReward": (0.5, 0.25, 5_000_000_000),  # keep a floor of it
        #"PossessionReward": (0.75, 0.25, 5_000_000_000),
    }

    # Auto-tuned weights: {name: (budget, minWeight, maxWeight)}. The weight moves so the
    # reward pays about `budget` per player step: up while the bot rarely does it, down
    # as it does it more (so it can't farm it). Starts at the makeEnv weight. Watch
    # "Reward Weight/..." and "Reward Tune/... Rate" in wandb
    cfg.rewardAutoTune = {
       #"ChainDashReward": (0.01, 0.001, 300),
       #"WavedashReward": (0.004, 0, 300)
    }


def main():
    cfg = LearnerConfig()
    configureRun(cfg)
    configurePPO(cfg)
    configureControllers(cfg)
    configureTransfer(cfg)
    configureLeague(cfg)
    configureRewardWeights(cfg)

    # modal_app.py replaces the global name Learner, keep building it through that name
    learner = Learner(makeEnv, cfg)
    learner.start(stepCallback)


if __name__ == "__main__":
    main()
