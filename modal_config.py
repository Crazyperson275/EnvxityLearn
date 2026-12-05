# Settings for training on Modal (modal_app.py). This is the only file to edit for that.
#
# Rewards, obs, hyperparameters etc. still come from main.py, which Modal runs as it is
# at the moment you start training. Local training never reads this file.

# Which training run on Modal. Each name has its own checkpoints, change it to start another run
RUN_NAME = "test"

# Machine
GPU = "A100"       # "T4", "L4", "A10", "L40S", "A100", "H100", ...
CPU_CORES = 32    # Physical cores (2 threads each). Stepping the games is CPU bound, so this matters a lot
MEMORY_GB = 32
ENV_THREADS = 0   # Game stepping threads, 0 = 2 * CPU_CORES

# Settings from main.py that should be different on Modal, by their name on cfg. Examples:
#   {"numGames": 2048}
#   {"ppo.timestepsPerIteration": 1_000_000, "ppo.batchSize": 1_000_000, "ppo.miniBatchSize": 50_000}
OVERRIDES = {"ppo.miniBatchSize": 200_000, "tsPerBackup": 0, "numGames": 1500}

# Training saves and restarts itself in a fresh container this often (Modal's limit is 24 hours).
# It can do that 10 times, then stops
SESSION_HOURS = 23

# Modal secret holding WANDB_API_KEY, for cfg.sendMetrics.
# Create it once with: modal secret create wandb-secret WANDB_API_KEY=<key>
# None = no secret, wandb runs offline (no online charts)
WANDB_SECRET = "wandb-secret"

# Folders git doesn't track that main.py reads, uploaded next to the code (paths from the project folder).
# Add the folder here if cfg.transferFrom or cfg.externalOpponents point somewhere new
UPLOAD_FOLDERS = [
    "collision_meshes",
    "out/build/x64-RelWithDebInfo/other models",

]

# Where your own computer's checkpoints are, for "push" and "pull". RLMind.exe saves here;
# if you train with "python main.py" from the project folder it's just "checkpoints"
LOCAL_CHECKPOINTS = "out/build/x64-RelWithDebInfo/checkpoints"

# Modal names
APP_NAME = "rlmind"
VOLUME_NAME = "rlmind-training"  # Where Modal keeps checkpoints
