"""Trains main.py on a Modal GPU. Settings are in modal_config.py.

    py -3.13 modal_app.py train     start or resume. Ctrl+C saves and quits, again stops without saving
    py -3.13 modal_app.py stop      save and quit, from another terminal
    py -3.13 modal_app.py status    what's running, newest checkpoint on each side
    py -3.13 modal_app.py push      upload this computer's newest checkpoint to Modal
    py -3.13 modal_app.py pull      download Modal's newest checkpoint to this computer

train --fresh starts a new model although this computer has checkpoints.
push --force replaces what Modal has; pull --force replaces newer local checkpoints (moved to a backup folder).

Use a Python that has Modal installed (here that is py -3.13). Needs "pip install modal" and
"modal setup" once. Modal bills your account while the image builds and while training runs.

Nothing here keeps its own copy of the project: each "train" uploads the current main.py,
learn/, sim/ and RocketSim/, installs requirements.txt and rebuilds _sim if the native
sources changed.
"""
import _thread
import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import modal

import modal_config as config

ROOT = Path(__file__).resolve().parent
REMOTE = "/root/rlmind"
VOLUME_DIR = "/vol"
COMMIT_EVERY_S = 120
POLL_S = 10
HEARTBEAT_STALE_S = 90
# Checkpoint subfolders that travel with the newest save in push/pull
EXTRA_FOLDERS = ("policy_versions", "exploiters", "best")


def _skipNative(path):
    path = Path(path)
    return path.suffix in (".py", ".pyc", ".pyd", ".so") or bool({"target", "__pycache__"} & set(path.parts))


def _skipNonPython(path):
    return Path(path).suffix != ".py"


# The slow layers: they only rebuild when requirements.txt or the native sources change
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "curl", "ca-certificates")
    .run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin"})
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .pip_install("cmake", "ninja")
    .add_local_file(ROOT / "CMakeLists.txt", f"{REMOTE}/CMakeLists.txt", copy=True)
    .add_local_file(ROOT / "RocketSim" / "Cargo.toml", f"{REMOTE}/RocketSim/Cargo.toml", copy=True)
    .add_local_file(ROOT / "RocketSim" / "README.md", f"{REMOTE}/RocketSim/README.md", copy=True)
    .add_local_dir(ROOT / "RocketSim" / "src", f"{REMOTE}/RocketSim/src", copy=True)
    .add_local_dir(ROOT / "sim", f"{REMOTE}/sim", copy=True, ignore=_skipNative)
    .run_commands(
        f'cd {REMOTE} && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(which python)" '
        "&& cmake --build build --target _sim")
    # Added when the container starts, so editing these never rebuilds anything
    .add_local_file(ROOT / "main.py", f"{REMOTE}/main.py")
    .add_local_dir(ROOT / "learn", f"{REMOTE}/learn", ignore=_skipNonPython)
    .add_local_dir(ROOT / "sim", f"{REMOTE}/sim", ignore=_skipNonPython)
    .add_local_python_source("modal_config")
)
# main.py's external opponent: just the weights, not the whole GalactusV2 folder
for name in ("SHARED_HEAD.lt", "POLICY.lt"):
    if (ROOT / "GalactusV2" / "rlbot" / name).is_file():
        image = image.add_local_file(ROOT / "GalactusV2" / "rlbot" / name, f"{REMOTE}/GalactusV2/rlbot/{name}")
for folder in config.UPLOAD_FOLDERS:
    if (ROOT / folder).is_dir():
        image = image.add_local_dir(ROOT / folder, f"{REMOTE}/{folder}")
    elif modal.is_local():
        print(f'modal_app: "{folder}" not found, not uploading it')

app = modal.App(config.APP_NAME, image=image)
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
# Stop requests and "a container is training this run" heartbeats
control = modal.Dict.from_name(f"{config.VOLUME_NAME}-control", create_if_missing=True)


class SessionEnded(Exception):
    """Raised after saving at SESSION_HOURS, so Modal's retry continues in a new container."""


def applyOverrides(cfg, overrides):
    for name, value in overrides.items():
        *path, last = name.split(".")
        target = cfg
        for part in path:
            target = getattr(target, part)
        if not hasattr(target, last):
            raise ValueError(f'modal_config.OVERRIDES: cfg has no setting "{name}"')
        setattr(target, last, value)
        print(f"modal_app: cfg.{name} = {value!r}")


@app.function(
    gpu=config.GPU,
    cpu=config.CPU_CORES,
    memory=int(config.MEMORY_GB * 1024),
    timeout=min(24 * 3600, int((config.SESSION_HOURS + 0.5) * 3600)),
    volumes={VOLUME_DIR: volume},
    secrets=[modal.Secret.from_name(config.WANDB_SECRET)] if config.WANDB_SECRET else [],
    retries=modal.Retries(max_retries=10, initial_delay=0.0, backoff_coefficient=1.0),
    single_use_containers=True,
    max_containers=1,
)
def train(runName: str, launchedAt: float):
    started = time.time()
    quitEvent, done = threading.Event(), threading.Event()
    reason = []  # Why quitEvent was set
    killed = []  # Set by a second Ctrl+C: quit now, without saving

    def stopRequested():
        return control.get(f"stop:{runName}", 0) >= launchedAt

    # Heartbeat, stop requests, the session limit and volume commits
    def monitor():
        lastCommit = time.time()
        while True:
            try:
                control[f"heartbeat:{runName}"] = time.time()
                if not quitEvent.is_set():
                    if stopRequested():
                        reason.append("stop")
                    elif time.time() - started > config.SESSION_HOURS * 3600:
                        reason.append("session")
                    if reason:
                        print(f"modal_app: {reason[0]} requested, saving after this iteration", flush=True)
                        quitEvent.set()
                if not killed and not done.is_set() and control.get(f"kill:{runName}", 0) >= launchedAt:
                    killed.append(True)
                    _thread.interrupt_main()  # KeyboardInterrupt in the training thread
                if time.time() - lastCommit > COMMIT_EVERY_S:
                    lastCommit = time.time()
                    volume.commit()
            except Exception as e:  # A commit racing a write etc, the next round retries
                print(f"modal_app: monitor: {e!r}", flush=True)
            if done.wait(POLL_S):
                return

    if stopRequested():
        return "stopped"

    os.environ["RLMIND_THREADS"] = str(config.ENV_THREADS or int(2 * config.CPU_CORES))  # Read when sim is imported
    os.environ["WANDB_DIR"] = "/tmp"
    if not config.WANDB_SECRET:
        os.environ["WANDB_MODE"] = "offline"

    # cfg.checkpointFolder is relative, so it lands on the volume
    runFolder = os.path.join(VOLUME_DIR, runName)
    os.makedirs(runFolder, exist_ok=True)
    os.chdir(runFolder)
    sys.path.insert(0, REMOTE)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU in this container")
        print(f"modal_app: run \"{runName}\" on {torch.cuda.get_device_name(0)}, "
              f"{os.environ['RLMIND_THREADS']} env threads", flush=True)

        import main

        Learner = main.Learner

        # main.main() builds cfg and then the Learner, this is the step in between
        def makeLearner(makeEnv, cfg):
            if cfg.renderMode:
                raise ValueError("cfg.renderMode is on in main.py, turn it off to train on Modal")
            applyOverrides(cfg, config.OVERRIDES)
            learner = Learner(makeEnv, cfg)
            learner.quitEvent = quitEvent
            return learner

        main.Learner = makeLearner
        main.main()
    except KeyboardInterrupt:
        if not killed:
            raise  # Preemption etc, Modal handles those
        return "stopped without saving"
    except Exception:
        # Not re-raised: retrying a real error would just pay for it 10 more times
        traceback.print_exc()
        return "failed, see the error above"
    finally:
        done.set()
        thread.join(timeout=60)
        volume.commit()
        control.pop(f"heartbeat:{runName}", None)

    if reason == ["session"] and not stopRequested():
        raise SessionEnded("Saved at the session limit, continuing in a new container (not an error)")
    return "stopped" if reason else "finished"


# ---- Everything below runs on your computer ----

def localCheckpoints():
    return ROOT / config.LOCAL_CHECKPOINTS


def newestLocal():
    folder = localCheckpoints()
    if not folder.is_dir():
        return None
    saves = [int(p.name) for p in folder.iterdir() if p.name.isdigit() and (p / "models.pt").is_file()]
    return max(saves, default=None)


def remoteList(path, recursive=False):
    for wait in (5, 15, 30, None):
        try:
            return list(volume.listdir(path, recursive=recursive))
        except (FileNotFoundError, modal.exception.NotFoundError):
            return []
        except modal.exception.ResourceExhaustedError:
            if wait is None:
                raise
            print(f"modal_app: Modal is rate limiting file listings, retrying in {wait}s")
            time.sleep(wait)


def remoteCheckpointRoot():
    return f"{config.RUN_NAME}/checkpoints"


def newestRemote():
    # One recursive listing: a call per save folder runs into Modal's rate limit
    root = remoteCheckpointRoot()
    paths = (entry.path.strip("/").removeprefix(root + "/").split("/") for entry in remoteList(root, recursive=True))
    return max((int(p[0]) for p in paths if len(p) == 2 and p[0].isdigit() and p[1] == "models.pt"), default=None)


def isRunning():
    return time.time() - control.get(f"heartbeat:{config.RUN_NAME}", 0) < HEARTBEAT_STALE_S


def describe(timesteps):
    return "none" if timesteps is None else f"{timesteps:,} steps"


@app.local_entrypoint()
def launch(fresh: bool = False, launched_at: float = 0):
    if isRunning():
        raise SystemExit(f'Run "{config.RUN_NAME}" is already training on Modal (py -3.13 modal_app.py stop)')
    remote, local = newestRemote(), newestLocal()
    if remote is None and local is not None and not fresh:
        raise SystemExit(
            f'Modal has no checkpoint for run "{config.RUN_NAME}", but this computer has one at {describe(local)}.\n'
            "  Continue it on Modal:  py -3.13 modal_app.py push    then train again\n"
            "  Start a new model:     py -3.13 modal_app.py train --fresh")
    print(f'Run "{config.RUN_NAME}": ' + ("new model" if remote is None else f"resuming at {describe(remote)}"))
    # launched_at is from before the image build, so a Ctrl+C during the build counts too
    call = train.spawn(config.RUN_NAME, launched_at or time.time())
    print("Started.")
    result = call.get()
    print(f"Training {result}")
    if result.startswith("failed"):
        raise SystemExit(1)


def stop():
    control[f"stop:{config.RUN_NAME}"] = time.time()
    if isRunning():
        print(f'Asked run "{config.RUN_NAME}" to save and quit, it does so after the current iteration.')
    else:
        print(f'Run "{config.RUN_NAME}" doesn\'t look like it\'s training. A start still in the queue will '
              f'cancel itself; "modal app stop {config.APP_NAME}" kills one without saving.')


def status():
    print(f'Run "{config.RUN_NAME}": {"training" if isRunning() else "not training"} on Modal')
    print(f"  Modal:         {describe(newestRemote())}")
    print(f"  This computer: {describe(newestLocal())}  ({localCheckpoints()})")


def push(force):
    if isRunning():
        raise SystemExit("That run is training on Modal, stop it first")
    local, remote = newestLocal(), newestRemote()
    if local is None:
        raise SystemExit(f"No checkpoint in {localCheckpoints()} (modal_config.LOCAL_CHECKPOINTS)")
    if remote is not None:
        if not force:
            raise SystemExit(f"Modal already has {describe(remote)} for this run, local is {describe(local)}.\n"
                             "  py -3.13 modal_app.py push --force  deletes Modal's copy and uploads yours")
        print("Deleting Modal's checkpoints for this run...")
        volume.remove_file(remoteCheckpointRoot(), recursive=True)
    names = [str(local)] + [n for n in EXTRA_FOLDERS if (localCheckpoints() / n).is_dir()]
    print(f"Uploading {', '.join(names)}...")
    with volume.batch_upload(force=True) as batch:
        for name in names:
            batch.put_directory(localCheckpoints() / name, f"/{remoteCheckpointRoot()}/{name}")
    print(f'Done, Modal run "{config.RUN_NAME}" is at {describe(local)}')


def download(remotePath, localPath):
    prefix = remotePath.strip("/") + "/"
    for entry in remoteList(remotePath, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        target = localPath / entry.path.strip("/")[len(prefix):]
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            for chunk in volume.read_file(entry.path):
                f.write(chunk)


def pull(force):
    remote, local = newestRemote(), newestLocal()
    if remote is None:
        raise SystemExit(f'Modal has no checkpoint for run "{config.RUN_NAME}"')
    if local is not None and local > remote and not force:
        raise SystemExit(f"This computer is ahead ({describe(local)}, Modal {describe(remote)}), "
                         "training here would ignore the download.\n"
                         "  py -3.13 modal_app.py pull --force  moves the newer local saves to a backup and takes Modal's")

    folder = localCheckpoints()
    stamp = int(time.time())
    incoming = folder.parent / f"{folder.name}.incoming-{stamp}"
    backup = folder.parent / f"{folder.name}.backup-{stamp}"
    remoteNames = {Path(e.path).name for e in remoteList(remoteCheckpointRoot())}
    names = [str(remote)] + [n for n in EXTRA_FOLDERS if n in remoteNames]
    for name in names:
        print(f"Downloading {name}...")
        download(f"{remoteCheckpointRoot()}/{name}", incoming / name)

    # Only swapped in once everything arrived. Nothing is deleted, replaced folders move to the backup
    folder.mkdir(parents=True, exist_ok=True)
    replaced = [p for p in folder.iterdir() if p.name in names or (p.name.isdigit() and int(p.name) > remote)]
    if replaced:
        backup.mkdir()
        for p in replaced:
            shutil.move(str(p), str(backup / p.name))
        print(f"Moved the replaced local folders to {backup}")
    for name in names:
        shutil.move(str(incoming / name), str(folder / name))
    incoming.rmdir()
    print(f"Done, {folder} is at {describe(remote)}")


# Follows the "modal run" process and turns Ctrl+C into stop requests
def watch(process, launchedAt):
    presses = []
    previous = signal.signal(signal.SIGINT, lambda *_: presses.append(True))
    handled = 0
    try:
        while process.poll() is None:
            time.sleep(0.2)
            if len(presses) == handled:
                continue
            handled += 1
            if handled == 1:
                control[f"stop:{config.RUN_NAME}"] = time.time()
                if isRunning():
                    print("\nSaving and stopping... (Ctrl+C again to stop now without saving)", flush=True)
                else:
                    # Still building or queued: nothing to save, and the stop request cancels a queued start
                    process.terminate()
                    print("\nCancelled, training had not started.", flush=True)
            elif handled == 2:
                control[f"kill:{config.RUN_NAME}"] = time.time()
                print("\nStopping now without saving...", flush=True)
            else:
                process.terminate()
                print(f'\nStopped watching. Check "py -3.13 modal_app.py status", '
                      f'"modal app stop {config.APP_NAME}" forces it.', flush=True)
        return process.wait()
    finally:
        signal.signal(signal.SIGINT, previous)


def cli():
    parser = argparse.ArgumentParser(description="Train on Modal, settings in modal_config.py")
    parser.add_argument("command", choices=["train", "stop", "status", "push", "pull"])
    parser.add_argument("--fresh", action="store_true", help="train: start a new model")
    parser.add_argument("--force", action="store_true", help="push/pull: replace the other side")
    args = parser.parse_args()

    if args.command == "train":
        launchedAt = time.time()
        command = [sys.executable, "-m", "modal", "run", "--detach", str(Path(__file__).resolve()),
                   "--launched-at", str(launchedAt)]
        if args.fresh:
            command.append("--fresh")
        # The modal CLI prints characters the default Windows console encoding can't
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        # Its own process group, so Ctrl+C reaches only watch() and the logs keep coming while it saves
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        sys.exit(watch(subprocess.Popen(command, cwd=ROOT, env=env, **group), launchedAt))
    elif args.command == "stop":
        stop()
    elif args.command == "status":
        status()
    elif args.command == "push":
        push(args.force)
    else:
        pull(args.force)


if __name__ == "__main__":
    cli()
