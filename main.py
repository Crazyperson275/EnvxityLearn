import sys

import numpy as np

import sim
from learn import Learner, LearnerConfig


numGames = 1024  # More games use more RAM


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
    # attention=True: query + tokens for cfg.ppo.attention; ballPred adds 5 predicted ball tokens (0.25-2s)
    env.obsBuilder = sim.EnvixityOBSPadded(maxPlayers=3, ballPred=True, attention=True)
    env.actionParser = sim.LookupTableAction()
    env.mutator = sim.CombinedMutator([
        (sim.KickoffMutator(), 0.3),
        (sim.RandomMutator(True, True, False), 0.4),
        (sim.RandomMutator(True, True, True), 0.3)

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
    cfg.tickSkip = 4
    cfg.actionDelay = cfg.tickSkip - 1
    cfg.randomSeed = -1

    ts_itr = 1_00_000

    cfg.ppo.timestepsPerIteration = ts_itr
    cfg.ppo.batchSize = ts_itr
    cfg.ppo.miniBatchSize = 25_000  # Micro-batch per forward/backward (grads accumulate up to batchSize); lower if too much VRAM is used
    cfg.ppo.epochs = 1
    # Samples for the Post-Update KL/Clip/Entropy metrics (default 100k); only the
    # KL controller reads them (off below), so 25k just saves a forward pass
    cfg.ppo.klEvalSamples = 25_000

    cfg.tsPerSave = 10_000_000
    cfg.checkpointsToKeep = 10

    # wandb run name. Change it (e.g. "rlmind-run-2") to start a new wandb run with clean
    # graphs; the model carries on from its checkpoint. Restarts with the same name
    # keep logging to the same run
    cfg.metricsRunName = "cata3 1s attn"
    # The attention model can't resume the flat run's checkpoints, so it gets its own folder

    # Press 'B' while training to back up the model, all settings, the rewards and this
    # file to cfg.backupFolder. tsPerBackup > 0 also does it every that many steps,
    # keeping the newest backupsToKeep of those (one is ~1GB with a full version pool)
    cfg.backupFolder = "backups"
    cfg.tsPerBackup = 1_000_000_000
    cfg.backupsToKeep = 5

    # This is the scale for normalized entropy, it doesn't need changing if you add more actions
    # Starting point for the entropy controller below, it takes over from here
    cfg.ppo.entropyScale = 0.035
    cfg.ppo.gaeGamma = 0.99
    # Gamma slider: gaeGamma ramps linearly up to gammaEnd over gammaSteps RL steps
    # (survives restarts, held at the end afterwards). Shows as "GAE Gamma" in the
    # printout and graphs in wandb
    cfg.ppo.gammaEnd = 0.99885
    cfg.ppo.gammaSteps = 20_000_000_000
    cfg.ppo.policyLR = 1.5e-4
    cfg.ppo.criticLR = 1.5e-4

    # (adv - mean) / std per minibatch: decouples update size from reward drift.
    # Last run averaged |adv| = 0.23, this centers it to ~0.8 and mean-centers each batch
    cfg.ppo.normalizeAdvantages = True

    # Attention encoder (learn/ppo.py AttentionEncoder): the self query attends to the ball,
    # ball prediction and car tokens; policy/critic layers below run on its output
    cfg.ppo.attention = True
    cfg.ppo.attentionSize = 128
    cfg.ppo.attentionHeads = 4
    cfg.ppo.attentionBlocks = 2
    # [] = policy and critic each get their own encoder; e.g. [1024] = one encoder into a
    # shared layer feeding both. Changing it needs a fresh checkpoint folder
    cfg.ppo.sharedHead.layerSizes = [1024, 1024, 1024]
    cfg.ppo.policy.layerSizes = [1024, 1024]
    cfg.ppo.critic.layerSizes = [1024, 1024]

    # Muon (learn/muon.py): the hidden 1024-wide matrices get orthogonalized momentum
    # updates; the input layer, the logit/value heads, biases and LayerNorm stay on
    # Adam. The Muon step is RMS-matched to Adam, so policyLR/criticLR, their decay and
    # the KL controller carry over; muonLRScale multiplies the Muon half only (the
    # knob to sweep: 1, 2, 4 - RL results credit Muon with tolerating bigger steps).
    # Compare "... Update RMS" and "Post-Update KL" against an Adam run; kl.enabled
    # below can calibrate the LR automatically. Set optim = "adam" to go back.
    # First-20-iteration smoke runs (fresh model, LR 1.5e-4): at 1.0 Post-Update KL ran
    # ~4x under Adam's and explained variance 0.34 vs Adam's 0.55; at 2.0 explained
    # variance matched Adam (0.54) with lower, steadier KL/clip fraction than Adam
    # (clip fraction <= 1% vs Adam's ~20% early)
    for modelCfg in (cfg.ppo.sharedHead, cfg.ppo.policy, cfg.ppo.critic):
        modelCfg.optim = "adamw"
    cfg.ppo.muonLRScale = 1.0
    cfg.ppo.muonMomentum = 0.95
    cfg.ppo.muonWeightDecay = 0  # Matches the Adam baseline (no decay)

    cfg.ppo.useTF32 = False
    cfg.ppo.useFP16 = True

    # Entropy controller: keeps normalized entropy ABOVE 0.5 (floorMode: only pushes when
    # below it, otherwise the scale slowly relaxes). Set targetStart/targetEnd to anneal
    # the floor down later in the run, e.g. 0.5 -> 0.25 over targetScheduleSteps
    ent = cfg.entropyController
    ent.enabled = True
    ent.floorMode = True
    ent.targetStart = 0.5
    ent.targetEnd = 0.5

    cfg.skillTracker.enabled = True

    # Early stop: saves and quits once the skill tracker's Bradley-Terry Elo hasn't beaten
    # its best period by minDelta (plus zScore standard errors) for patienceSteps. Each new best is copied to checkpoints/best.
    # A stopped run stops again on resume: raise patienceSteps or set resetOnStart
    cfg.earlyStop.enabled = True
    cfg.earlyStop.patienceSteps = 10_000_000_000
    cfg.earlyStop.minDelta = 10.0

    # Health-aware LR controller: holds the real update size (Post-Update KL, measured
    # after the optimizer step) near klTarget with smoothing, a deadband and capped steps,
    # brakes on KL/clip spikes or non-finite grads, and won't raise the LR while the
    # critic's explained variance drops or entropy is under its floor. Bounded
    # [0.25, 3] around the decayed LR. (The old pre-step "Mean KL Divergence" was only
    # numerical noise with one optimizer step per iteration, so the old 0.03 target was
    # never reachable.) Watch "Post-Update KL" for a few iterations and adjust klTarget
    kl = cfg.klController
    kl.enabled = False
    kl.klTarget = 0.015

    # Transfer learning: load the model this path points to as a frozen teacher and
    # pre-train the fresh model by distillation - it learns to reproduce the
    # teacher's outputs (action distribution + critic value) on situations from
    # teacher self-play, so the new model can use a different architecture (resized
    # layers, MLP <-> attention). A teacher trained on a different team size works
    # too (this 1v1 model teaching the 2v2 student): the teacher watches a projected
    # obs - itself + the opponent nearest the ball - so its 1s habits become the
    # baseline that PPO then shapes into real 2s play. Ignored when resuming a checkpoint
    # This flat envixityobspadded:1 model (maxPlayers=3) watches the attention env through
    # distill's makeEnvixityAttnGather (same maxPlayers only)
    #cfg.transferFrom = r"out/build/x64-RelWithDebInfo/other models/1s 18.5b"
    cfg.transferDistillSteps = 20_000_000          # total env steps of distillation
    cfg.transferDistillPhaseSteps = 500_000       # steps per phase (budget/this = phase count)
    cfg.transferDistillEpochs = 2
    cfg.transferDistillLR = 2e-4
    cfg.transferDistillStudentActPortion = 0.25   # last portion: student acts, teacher labels

    # Teacher pull: after distillation, every learn step adds a KL-toward-teacher
    # term, so PPO can't tear the distilled behavior down while rewards take time
    # to accumulate. Two shapes:
    #   Constant: end weight == start weight -> the pull holds that strength forever
    #             (transferPullSteps is ignored; the teacher stays resident for the
    #             whole run, paying its forward pass every learn step)
    #   Fade:     end weight < start weight -> linear fade over transferPullSteps
    #             RL steps, then held at the end weight (teacher freed when it hits
    #             ~0). Watch "Teacher Pull Loss" next to "Policy Loss"/"Policy
    #             Entropy": if the pull dominates (orders of magnitude larger),
    #             lower the weights; if the model drifts off the teacher too fast,
    #             raise them. A permanent pull also suppresses measured KL, so the
    #             KL controller may hold LR high - lower klTarget if it pins
    cfg.transferPullWeight = .2
    cfg.transferPullEndWeight = 0
    cfg.transferPullSteps = 3_000_000_000           # fade length (only used when end < start)

    # 10% of games: orange side plays a random saved version (blue still trains).
    # Diversifies self-play past "beat your own mirror"; re-picks a version each time a
    # new one is saved (every tsPerVersion steps). Trained steps/iteration drop by ~5%
    cfg.pastOpponentChance = 0.2
    cfg.tsPerVersion = 50_000_000
    cfg.maxOldVersions = 32
    # Full pool: drop the version the agent beats most (not the oldest)
    cfg.evictBeatenVersions = True
    cfg.evictMinGames = 400

    # PFSP: the past-opponent version is now sampled by priority from the agent's
    # tracked win rate against each saved version (measured from these games as they
    # run) instead of uniformly - competitive versions dominate the rotation while
    # dominated ones fade out. See PFSPConfig for the knobs
    cfg.pfsp.enabled = True
    cfg.pfsp.numOpponents = 4

    # External opponents: previously trained models (other runs, other architectures,
    # even a model trained at another team size) mixed into the same pool as extra opponents.
    # Paths point at a models.pt or its checkpoint folder (relative = project
    # folder) - use frozen checkpoints, not a folder an active run is still writing.
    # externalFloor reserves a minimum share of the opponent draws for them, so they
    # don't fade out of the rotation once the agent starts beating them
    # GalactusV2 (learn/galactus.py): it plays from its own obs and at its own tick
    # skip 8, only the .lt weights in this folder are read
    #cfg.externalOpponents = [r"GalactusV2/rlbot"]
    #cfg.externalOpponents = [r"out/build/x64-RelWithDebInfo/other models/1s 18.5b", r"GalactusV2/rlbot"]
    cfg.galactusDeterministic = True  # False samples its actions instead
    # At least this share of the opponent draws, so it stays in rotation once beaten
    cfg.pfsp.externalFloor = 0.0

    # Main exploiter phases (AlphaStar): every everySteps the main run pauses and the
    # model, starting from the main weights, trains as blue in every game against a
    # frozen copy of the main agent until it beats it targetWinRate of the time (after
    # minSteps) or hits maxSteps. Good ones are saved to checkpoints/exploiters/ and
    # join the past-opponent games above in their own slice. Then the main state
    # (weights, optimizers, controllers) is restored exactly and main training goes
    # on. Win rate counts timeouts/no-touch as half a win (AlphaStar's draws). Wandb
    # logs the phase under Exploiter/ keys, checkpoints/exploiters/phases.jsonl
    # every finished phase. 'Q' mid-phase saves the phase progress, the next start
    # resumes it
    cfg.exploiter.enabled = False
    cfg.exploiter.everySteps = 5_000_000_000
    cfg.exploiter.minSteps = 500_000_000
    cfg.exploiter.maxSteps = 1_500_000_000
    cfg.exploiter.targetWinRate = 0.7
    cfg.exploiter.publishMinWinRate = 0.6  # A timed-out exploiter below this is dropped
    cfg.exploiter.maxInPool = 8  # Published exploiters kept in the pool (the most-beaten one retires)
    cfg.exploiter.retireWinRate = 0.75  # An exploiter the main agent beats this often leaves the pool
    # Main side: exploiters the agent hasn't beaten yet hold exploiterFloor of the
    # past-opponent games (0.4 of pastOpponentChance 0.2 = 8% of all games), and once
    # all are beaten exploiterCheckShare keeps checking it hasn't forgotten them
    cfg.pfsp.exploiterFloor = 0.0
    cfg.pfsp.exploiterCheckShare = 0.03

    cfg.overlapCollectAndLearn = True

    # Windows: keep full CPU speed while the window is minimized or unfocused (uses
    # more power, and competes harder with other programs)
    cfg.disablePowerThrottling = True

    # Reward weight schedules: {name: (start, end, endSteps)}, linear from step 0
    # cfg.rewardSchedules = {
    #     "AerialDistanceReward": (1, 0, 5_000_000_000),   # fade the shaping out
    #     "PossessionReward": (0.5, 0.25, 5_000_000_000),  # keep a floor of it
    # }
    cfg.rewardSchedules = {
        #"PossessionReward": (0.75, 0.25, 5_000_000_000),  # keep a floor of it"
    }


    # Auto-tuned weights: {name: (budget, minWeight, maxWeight)}. The weight moves so the
    # reward pays about `budget` per player step: up while the bot rarely does it, down
    # as it does it more (so it can't farm it). Starts at the makeEnv weight. Watch
    # "Reward Weight/..." and "Reward Tune/... Rate" in wandb
    cfg.rewardAutoTune = {
       #"ChainDashReward": (0.01, 0.001, 300),
       #"WavedashReward": (0.004, 0, 300)
    }

    cfg.renderTimeScale = 1.5
    cfg.sendMetrics = True  # wandb
    cfg.renderMode = False
    cfg.vizRewards = cfg.renderMode
    cfg.ppo.deterministic = cfg.renderMode

    learner = Learner(makeEnv, cfg)
    learner.start(stepCallback)


if __name__ == "__main__":
    main()
