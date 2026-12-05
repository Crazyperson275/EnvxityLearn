# Settings for training on Vast.ai (vast_app.py). This is the only file to edit for that.
#
# Rewards, obs, hyperparameters etc. still come from main.py, which the rented machine runs
# as it is at the moment you start training. Local training never reads this file.

# Which instance is yours. Change it to rent a second one for another run
RUN_NAME = "test"

# Which machines "train" offers you (cheapest first)
GPU_NAME = "RTX_5090"  # Vast's name with _ for spaces, e.g. "RTX_4090". "" = any GPU
MIN_CPUS = 32         # vCPUs. Stepping the games is CPU bound, so this matters a lot
MIN_CPU_GHZ = 4.5     # Top clock Vast lists; leaves out the slow-clocked server chips. 0 = any
MIN_CPU_RAM_GB = 32
MIN_GPU_RAM_GB = 10
MIN_CUDA = 13.0        # Newest CUDA the host's driver supports, for requirements.txt's torch
MIN_RELIABILITY = 0.9
MAX_PRICE = 1.0       # $ per hour
DISK_GB = 16           # Fixed once rented
# One of Vast's own images: plain ubuntu:24.04 never got SSH ("ssh: command not found" in its log)
IMAGE = "vastai/base-image:stock-ubuntu24.04-2026-11-20"

ENV_THREADS = 0        # Game stepping threads, 0 = the instance's vCPUs

# Settings from main.py that should be different on Vast, by their name on cfg. Examples:
#   {"numGames": 2048}
# Backups are off: they'd stay on the rented disk
OVERRIDES = {"tsPerBackup": 0, "numGames": 1024,
             "ppo.timestepsPerIteration": 400_000, "ppo.batchSize": 400_000,
             "ppo.miniBatchSize": 200_000}

# While "train" is watching, copy the newest checkpoint to this computer this often
SYNC_MINUTES = 30

# If training ends by itself (crash, early stop) and nothing here deals with it, the
# instance stops itself after this long, which ends the GPU billing. 0 = never
SELF_STOP_MINUTES = 10

# Folders git doesn't track that main.py reads, uploaded next to the code (paths from the project
# folder). Add the folder here if cfg.transferFrom or cfg.externalOpponents point somewhere new,
# e.g. "out/build/x64-RelWithDebInfo/other models". GalactusV2's weights are included by themselves
UPLOAD_FOLDERS = ["collision_meshes"]

# Where your own computer's checkpoints are. RLMind.exe saves here; if you train with
# "python main.py" from the project folder it's just "checkpoints"
LOCAL_CHECKPOINTS = "out/build/x64-RelWithDebInfo/checkpoints"
