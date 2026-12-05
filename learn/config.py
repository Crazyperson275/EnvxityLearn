import os
from dataclasses import dataclass, field

from .earlystop import EarlyStopConfig
from .entropy import EntropyControllerConfig
from .exploiter import ExploiterConfig
from .kl import KLControllerConfig
from .opponents import PFSPConfig
from .paths import projectFolder
from .ppo import PPOConfig
from .versions import SkillTrackerConfig


@dataclass
class LearnerConfig:
    numGames: int = 300

    # RocketSim's broadphase mode: "light", "balanced" or "heavy". Same simulation
    # results; light was the fastest measured in 1v1 (not measured with more cars)
    arenaMemMode: str = "light"

    tickSkip: int = 8
    actionDelay: int = 7

    # Plays the newest save in RocketSimVis instead of training, switching to newer saves as they appear
    renderMode: bool = False
    renderTimeScale: float = 1.2  # 2 = twice real speed

    # Extra per-step reward data for the reward panel in RocketSimVis.
    # Always on in render mode; this flag turns it on during training too.
    vizRewards: bool = False

    ppo: PPOConfig = field(default_factory=PPOConfig)

    # Checkpoints are saved here as timestep-numbered subfolders, empty disables saving
    checkpointFolder: str = "checkpoints"
    tsPerSave: int = 1_000_000
    checkpointsToKeep: int = 8

    # Backups (see backup.py): the checkpoint with its policy versions and exploiters,
    # all of these settings, the rewards, and main.py. Press 'B' to make one, or set
    # tsPerBackup > 0 for automatic ones. Relative paths work like checkpointFolder's.
    # backupsToKeep limits the automatic ones only (0 keeps all)
    backupFolder: str = "backups"
    tsPerBackup: int = 0
    backupsToKeep: int = 5

    # Windows only: opt the process out of background power throttling (EcoQoS), which
    # otherwise slows env stepping a lot while the window is minimized or unfocused.
    # Costs power and heat, and competes harder with whatever else is running
    disablePowerThrottling: bool = True

    randomSeed: int = -1  # -1 uses the current time
    device: str = "auto"  # auto, cuda or cpu

    standardizeReturns: bool = True
    maxReturnSamples: int = 150

    addRewardsToMetrics: bool = True
    maxRewardSamples: int = 50  # Games sampled per step for reward metrics
    rewardSampleRandInterval: int = 8  # Reward metrics are sampled on about 1 in this many steps

    # Saved copies of the policy, needed for the skill tracker
    savePolicyVersions: bool = False
    tsPerVersion: int = 25_000_000
    maxOldVersions: int = 32
    # Once the pool holds maxOldVersions, drop the version the live agent beats most
    # (highest tracked past-opponent win rate, over at least evictMinGames games)
    # instead of the oldest. Falls back to the oldest while nothing is measured enough
    evictBeatenVersions: bool = False
    evictMinGames: int = 20

    # Bradley-Terry Elo ratings from games against old versions (turns on savePolicyVersions)
    skillTracker: SkillTrackerConfig = field(default_factory=SkillTrackerConfig)

    # Fraction of games where the orange side plays a random saved policy version
    # instead of the live policy (turns on savePolicyVersions). Those players' steps
    # aren't trained on, so trained steps per iteration drop by about half this fraction
    pastOpponentChance: float = 0

    # Prioritized fictitious self-play for the past opponents above: samples versions
    # weighted by a priority from the agent's tracked win rate against them instead of
    # uniformly at random - competitive versions dominate the rotation, dominated ones
    # fade out
    pfsp: PFSPConfig = field(default_factory=PFSPConfig)

    # Previously trained models to also play against, alongside the saved versions
    # of this run (paths to a models.pt or its checkpoint folder, relative paths
    # resolve from the project folder). They join the same PFSP pool - sampled by
    # tracked win rate like any past version, with pfsp.externalFloor to keep them
    # from fading out once beaten. Each keeps its own architecture and obs size: a
    # 1v1 model in a bigger env plays through an obs projection (each player
    # independently sees itself + the opponent nearest the ball, no teammate
    # awareness, so win rates against it aren't comparable with full-team
    # opponents). Point at frozen checkpoints - a models.pt an active run is still
    # writing changes its identity (and tracked stats) on every save. Needs
    # pastOpponentChance > 0; with externals configured, the opponent pool is
    # non-empty from the first iteration of a fresh run
    externalOpponents: list = field(default_factory=list)
    # A folder with GalactusV2's SHARED_HEAD.lt and POLICY.lt can be listed above too
    # (see galactus.py). True plays its most likely action, like its RLBot build does
    galactusDeterministic: bool = True

    # AlphaStar-style main exploiter phases (see ExploiterConfig): every
    # exploiter.everySteps, main training pauses while the live model, starting
    # from the main weights, trains to beat a frozen copy of the main agent; a
    # strong enough result is published to <checkpointFolder>/exploiters/ and
    # joins the past-opponent pool (pfsp.exploiterFloor), then the main state is
    # restored exactly. Needs pastOpponentChance > 0
    exploiter: ExploiterConfig = field(default_factory=ExploiterConfig)

    # Truncates every game's first episode at a random step when a fresh EnvSet is
    # made, spreading episode phases (all arenas start synchronized and near-constant
    # episode lengths keep whole waves of them terminating on the same step forever,
    # which makes collect() overshoot timestepsPerIteration by up to a full wave)
    staggerFirstEpisodes: bool = True

    # Collects the next batch on a second thread with a frozen snapshot of the
    # policy while the current batch learns: collection (CPU) and learning (GPU)
    # overlap instead of alternating. Each batch is collected with the weights from
    # (at most) one update earlier. learn() uses the same PPO objective as the
    # sequential loop (clip against the behaviour log probs), which absorbs that lag
    # like any other stale data; "Mean KL Divergence" shows the staleness. "Timing/Learner Idle" /
    # "Timing/Collector Idle" show which side is the bottleneck. Smaller
    # ppo.miniBatchSize (e.g. 25k) lets the collector's inference interleave with
    # learning better. CUDA only; off falls back to the sequential loop
    overlapCollectAndLearn: bool = True

    # Debug: every N collect passes, re-derive the stored behaviour log probs of a
    # few trainable players eagerly from the weights that acted (and, in overlap
    # mode, check every snapshot publish landed). Raises on a mismatch; reports
    # "Debug/Behaviour LogProb Err". 0 = off
    checkBehaviourLogProbs: int = 0

    # Queue the main actor's and every past-opponent actor's CUDA graph replay back
    # to back and sync the GPU once per pass, instead of a full round trip per actor
    # (with 4 opponents that was 5 syncs per pass, each waiting behind learner work)
    batchActorSync: bool = True

    # Watchdog: if no iteration finishes for this many seconds, every thread's
    # Python stack is printed to stderr (repeating at the same interval), so a hang
    # shows where each thread is stuck instead of a silent freeze. Training keeps
    # going if it was only slow. 0 disables
    hangDumpSeconds: float = 600

    # Reward weight schedules: {rewardName: (startWeight, endWeight, endSteps)},
    # linear over totalTimesteps, held at endWeight afterwards. Names come from the
    # reward classes (ZeroSumReward passes through to the wrapped reward) and unknown
    # names are a startup error. Empty = weights stay whatever makeEnv set
    rewardSchedules: dict = field(default_factory=dict)

    # Auto-tuned reward weights {rewardName: (budget, minWeight, maxWeight)}, see
    # RewardAutoTuner. Starts from the makeEnv weight, saved in the checkpoint.
    # Needs addRewardsToMetrics
    rewardAutoTune: dict = field(default_factory=dict)

    # Adapts ppo.entropyScale each iteration to track a scheduled entropy target
    entropyController: EntropyControllerConfig = field(default_factory=EntropyControllerConfig)

    # Adapts the LR each iteration to hold Post-Update KL at klTarget,
    # as a bounded multiplier on top of the decay-scheduled LR
    klController: KLControllerConfig = field(default_factory=KLControllerConfig)

    # Saves and quits once the skill-tracker Elo stops improving (see EarlyStopConfig)
    earlyStop: EarlyStopConfig = field(default_factory=EarlyStopConfig)

    # Transfer learning: transferFrom points at a previous run's model (path to a
    # models.pt or its checkpoint folder, relative paths resolve from the project
    # folder). It's loaded as a frozen teacher and the fresh model is pre-trained by
    # distillation to reproduce the teacher's outputs (action distribution + critic
    # value) on situations from teacher self-play, so the architectures may differ
    # (resized layers, MLP <-> attention). Ignored when resuming a checkpoint
    transferFrom: str = ""

    # Distillation budget and phase size: the budget splits into phases of
    # transferDistillPhaseSteps collected steps each (independent of
    # timestepsPerIteration, so multiple phases always happen), learned for
    # transferDistillEpochs supervised epochs at transferDistillLR. The configured
    # policy/critic LRs resume afterwards
    transferDistillSteps: int = 3_000_000
    transferDistillPhaseSteps: int = 500_000
    transferDistillEpochs: int = 2
    transferDistillLR: float = 3e-4

    # Weight of the critic-value match (MSE) against the action-distribution match
    transferDistillValueWeight: float = 1

    # The last portion of phases is collected with the student acting while the
    # teacher still labels every state (DAgger-style: covers states the student
    # visits but the teacher never did). 0 = pure teacher self-play
    transferDistillStudentActPortion: float = 0.25

    # Early stop once the student-acting stage began: quits when the epoch-0 argmax
    # match holds >= minMatch for `patience` consecutive phases, or the epoch-0
    # action loss plateaus (<= 1% relative change) for that long
    transferDistillMinMatch: float = 0.98
    transferDistillPatience: int = 2

    # After distilling, plays the student against the teacher (side-balanced) and
    # reports the goal score - a sanity check that the transfer actually landed
    transferDistillEval: bool = True

    # Teacher pull: after the distillation phase, learn() keeps adding a
    # KL-toward-teacher term to every minibatch, so early PPO updates can't tear
    # down the distilled behavior before real rewards confirm it. The weight fades
    # linearly from transferPullWeight to transferPullEndWeight over
    # transferPullSteps of RL timesteps (anchored where RL starts, restored on
    # resume), held at the end weight afterwards. The teacher is freed once the
    # weight drops below 1e-2 with a zero end weight - with a NONZERO end weight
    # it stays resident forever, which is the configured behavior, not a leak
    transferPullWeight: float = 1
    transferPullEndWeight: float = 0
    transferPullSteps: int = 7_000_000_000

    # Critic pull toward the teacher's values. Off by default: the teacher's
    # critic predicts on its own return scale, which fights the student's fresh
    # return normalizer during RL
    transferPullValueWeight: float = 0

    sendMetrics: bool = True  # wandb
    metricsProjectName: str = "rlmind"
    metricsGroupName: str = "unnamed-runs"
    metricsRunName: str = "rlmind-run"

    collisionMeshesPath: str = os.path.join(projectFolder, "collision_meshes")
