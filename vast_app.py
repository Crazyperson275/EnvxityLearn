"""Trains main.py on a rented Vast.ai machine. Settings are in vast_config.py.

    py -3.13 vast_app.py train     rent (you pick the offer), upload, build, train, and watch.
                                   Ctrl+C saves, downloads and ends the rental.
                                   Closing the terminal leaves it training (and billing).
                                   Run it again to resume watching.
    py -3.13 vast_app.py stop      the same as Ctrl+C, from another terminal
    py -3.13 vast_app.py status    the instance, whether it's training, newest checkpoints
    py -3.13 vast_app.py pull      download the instance's checkpoints
    py -3.13 vast_app.py destroy   download, then delete the instance

train --force replaces the instance's checkpoints with this computer's newer ones.
pull --force replaces newer local checkpoints (moved to a backup folder).
destroy --force deletes without downloading.

Needs once: "py -3.13 -m pip install vastai" and "vastai set api-key <key>" (cloud.vast.ai,
Keys page), plus credit on the account. For wandb charts set WANDB_API_KEY in the terminal;
it is copied to the rented machine. Without it wandb runs offline.
"""
import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import urlparse

import vast_config as config

ROOT = Path(__file__).resolve().parent
REMOTE = "/workspace/rlmind"
VENV = "/workspace/venv"
LABEL = f"rlmind-{config.RUN_NAME}"
KEY = Path.home() / ".ssh" / "vast_rlmind"
# Checkpoint subfolders that travel with the newest save
EXTRA_FOLDERS = ("policy_versions", "exploiters", "best")
BOOT_TIMEOUT_S = 20 * 60
POLL_S = 15

SETUP = f"""set -e
export DEBIAN_FRONTEND=noninteractive
mkdir -p /workspace
free=$(df -BG --output=avail /workspace | tail -n 1 | tr -dc 0-9)
if [ ! -x {VENV}/bin/pip ] && [ "$free" -lt 25 ]; then
    echo "Only $free GB of disk free, rent with at least {config.DISK_GB} GB"; exit 1
fi
if ! dpkg -s build-essential curl ca-certificates >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y -qq build-essential curl ca-certificates
fi
[ -x "$HOME/.cargo/bin/cargo" ] || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
export PATH="$HOME/.cargo/bin:$PATH"
# uv brings its own Python 3.12, so it doesn't matter which one the rented image has
if [ ! -x {VENV}/bin/pip ]; then
    [ -x "$HOME/.local/bin/uv" ] || curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh | sh
    "$HOME/.local/bin/uv" venv --seed --python 3.12 --python-preference only-managed {VENV}
fi
. {VENV}/bin/activate
cd {REMOTE}
pip install -q -r requirements.txt cmake ninja vastai
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE={VENV}/bin/python
cmake --build build --target _sim
python -c "import torch, sim; assert torch.cuda.is_available(), 'torch sees no GPU on this machine'"
"""


# ---- Runs on the rented machine ----

def applyOverrides(cfg, overrides):
    for name, value in overrides.items():
        *path, last = name.split(".")
        target = cfg
        for part in path:
            target = getattr(target, part)
        if not hasattr(target, last):
            raise ValueError(f'vast_config.OVERRIDES: cfg has no setting "{name}"')
        setattr(target, last, value)
        print(f"vast_app: cfg.{name} = {value!r}")


def containerKey():
    # SSH sessions don't inherit the container's environment, its first process has it
    key = os.environ.get("CONTAINER_API_KEY")
    if not key:
        for item in Path("/proc/1/environ").read_bytes().split(b"\0"):
            if item.startswith(b"CONTAINER_API_KEY="):
                key = item.split(b"=", 1)[1].decode()
    return key


def remoteTrain(threads, instance):
    os.chdir(ROOT)
    Path("train.pid").write_text(str(os.getpid()))
    quitEvent = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: quitEvent.set())  # "save and quit"

    os.environ["RLMIND_THREADS"] = str(threads)  # Read when sim is imported
    wandbKey = Path.home() / ".wandb_key"
    if wandbKey.is_file():
        os.environ["WANDB_API_KEY"] = wandbKey.read_text().strip()
    else:
        os.environ["WANDB_MODE"] = "offline"

    result = "failed"
    try:
        import torch
        print(f"vast_app: {torch.cuda.get_device_name(0)}, {threads} env threads", flush=True)
        import main

        Learner = main.Learner

        # main.main() builds cfg and then the Learner, this is the step in between
        def makeLearner(makeEnv, cfg):
            if cfg.renderMode:
                raise ValueError("cfg.renderMode is on in main.py, turn it off to train on Vast")
            applyOverrides(cfg, config.OVERRIDES)
            cfg.checkpointFolder = "checkpoints"  # Where upload and download look
            learner = Learner(makeEnv, cfg)
            learner.quitEvent = quitEvent
            return learner

        main.Learner = makeLearner
        main.main()
        result = "saved" if quitEvent.is_set() else "finished"
    except BaseException:
        traceback.print_exc()
    finally:
        Path("train.exit").write_text(result)
        print(f"vast_app: training {result}", flush=True)

    # A requested save is being downloaded by whoever asked, so only unrequested ends stop themselves
    if result != "saved" and config.SELF_STOP_MINUTES > 0:
        time.sleep(config.SELF_STOP_MINUTES * 60)
        subprocess.run([f"{VENV}/bin/vastai", "stop", "instance", str(instance), "--api-key", containerKey()])


# ---- Everything below runs on your computer ----

def vast(*args):
    exe = shutil.which("vastai")
    if not exe:
        raise SystemExit('vastai is not installed: py -3.13 -m pip install vastai')
    # No stdin: a confirmation prompt we can't see must fail, not hang
    run = subprocess.run([exe, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    if run.returncode:
        raise SystemExit(f"vastai {args[0]} {args[1]} failed:\n{run.stdout}{run.stderr}")
    return run.stdout


def vastJson(*args):
    out = vast(*args, "--raw")
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        raise SystemExit(f"vastai {args[0]} {args[1]} didn't answer with JSON:\n{out}")


def findInstance():
    mine = [i for i in vastJson("show", "instances") if i.get("label") == LABEL]
    if len(mine) > 1:
        raise SystemExit(f'Several instances are labelled "{LABEL}" ({", ".join(str(i["id"]) for i in mine)}), '
                         "destroy the extra ones at cloud.vast.ai")
    return mine[0] if mine else None


def stopInstance(instanceId):
    out = vast("stop", "instance", str(instanceId))
    info = next((i for i in vastJson("show", "instances") if i["id"] == instanceId), None)
    if info and info.get("intended_status") != "stopped":
        raise SystemExit(f"Instance {instanceId} may NOT be stopped, check cloud.vast.ai. vastai said:\n{out}")
    print(f"Stopped instance {instanceId}, storage still bills")


def requireInstance():
    instance = findInstance()
    if instance is None:
        raise SystemExit(f'No Vast instance for run "{config.RUN_NAME}"')
    return instance


def offerQuery():
    gpu = f"gpu_name={config.GPU_NAME} " if config.GPU_NAME else ""
    if config.MIN_CPU_GHZ:
        gpu += f"cpu_ghz>={config.MIN_CPU_GHZ} "
    return (f"{gpu}num_gpus=1 cpu_cores_effective>={config.MIN_CPUS} cpu_ram>={config.MIN_CPU_RAM_GB} "
            f"gpu_ram>={config.MIN_GPU_RAM_GB} cuda_vers>={config.MIN_CUDA} reliability>{config.MIN_RELIABILITY} "
            f"disk_space>={config.DISK_GB} dph<={config.MAX_PRICE} inet_down>=100 verified=true rentable=true")


# Game stepping is CPU bound: the model and clock say more than the vCPU count alone
def cpuText(offer):
    return f"{offer.get('cpu_ghz') or 0:>4.1f} GHz  {offer.get('cpu_name') or '?'}"


def rent():
    offers = vastJson("search", "offers", offerQuery(), "-o", "dph", "--storage", str(config.DISK_GB))[:15]
    if not offers:
        raise SystemExit("No offers match, loosen the limits in vast_config.py")
    print(f"\n{'#':>2}  {'GPU':<16}{'vCPUs':>6}{'$/hour':>9}{'reliability':>13}  {'location':<18}CPU")
    for n, o in enumerate(offers, 1):
        reliability = o.get("reliability2") or o.get("reliability") or 0
        print(f"{n:>2}  {str(o.get('gpu_name')):<16}{o.get('cpu_cores_effective', 0):>6.0f}"
              f"{o.get('dph_total', 0):>9.3f}{reliability:>13.3f}  {str(o.get('geolocation', '')):<18}{cpuText(o)}")
    choice = input("\nRenting starts billing. Number to rent, anything else cancels: ").strip()
    if not (choice.isdigit() and 1 <= int(choice) <= len(offers)):
        raise SystemExit("Nothing rented")
    made = vastJson("create", "instance", str(offers[int(choice) - 1]["id"]), "--image", config.IMAGE,
                    "--disk", str(config.DISK_GB), "--ssh", "--direct", "--label", LABEL)
    if not made.get("success"):
        raise SystemExit(f"Renting failed: {made}")
    print(f"Rented instance {made['new_contract']}")
    return made["new_contract"]


# Takes over a machine rented on the website: labelling it makes every command find it
def adopt():
    others = [i for i in vastJson("show", "instances") if not i.get("label")]
    if not others:
        return None
    print("\nInstances on your account:")
    for n, i in enumerate(others, 1):
        print(f"{n:>2}  {i['id']}  {str(i.get('gpu_name')):<16}{i.get('cpu_cores_effective') or 0:>4.0f} vCPUs"
              f"{i.get('dph_total') or 0:>8.3f} $/hour  {i.get('actual_status')}  {cpuText(i)}")
    choice = input("Number to train on, Enter to rent a new one: ").strip()
    if not choice:
        return None
    if not (choice.isdigit() and 1 <= int(choice) <= len(others)):
        raise SystemExit("Cancelled")
    instanceId = others[int(choice) - 1]["id"]
    out = vast("label", "instance", str(instanceId), LABEL)
    instance = findInstance()
    if instance is None or instance["id"] != instanceId:
        raise SystemExit(f'Labelling failed, set the label "{LABEL}" on instance {instanceId} at cloud.vast.ai '
                         f"and train again. vastai said:\n{out}")
    return instance


def ensureKey():
    if not KEY.is_file():
        KEY.parent.mkdir(exist_ok=True)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(KEY)], check=True)
    return Path(f"{KEY}.pub").read_text().strip()


# For commands whose output is hidden: handed the console, one waiting for input (a prompt, or
# Windows' ssh not letting go of it) would sit there forever without a word
def quietly(args, timeout=60):
    try:
        return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 1, "", f"no answer after {timeout}s")


class Remote:
    """SSH to one instance, waiting for it to boot (and starting it if it was stopped)."""

    def __init__(self, instanceId):
        self.id = instanceId
        publicKey = ensureKey()
        deadline = time.time() + BOOT_TIMEOUT_S
        started, shown = False, None
        while True:
            info = next((i for i in vastJson("show", "instances") if i["id"] == instanceId), None)
            if info is None:
                raise SystemExit(f"Instance {instanceId} no longer exists")
            status = info.get("actual_status")
            if status != shown:
                shown = status
                print(f"Instance {instanceId}: {status or 'creating'}", flush=True)
            if status == "running":
                break
            if status in ("stopped", "exited") and not started and info.get("intended_status") == "stopped":
                print("Starting it again (billing resumes)...")
                vast("start", "instance", str(instanceId))
                started = True
            if time.time() > deadline:
                raise SystemExit(f"Instance {instanceId} didn't start: {info.get('status_msg')}\n"
                                 "  py -3.13 vast_app.py destroy --force   then train again picks another")
            time.sleep(POLL_S)
        self.info = info

        # Attaching fails harmlessly when the key is already there
        exe = shutil.which("vastai")
        print("Adding the SSH key...", flush=True)
        quietly([exe, "attach", "ssh", str(instanceId), publicKey])
        url = urlparse(vast("ssh-url", str(instanceId)).strip())
        self.args = ["ssh", "-i", str(KEY), "-p", str(url.port),
                     # Vast reuses addresses between instances, so each gets its own known_hosts
                     "-o", f"UserKnownHostsFile={KEY.parent / f'vast_known_hosts_{instanceId}'}",
                     "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                     "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30",
                     f"{url.username or 'root'}@{url.hostname}"]
        print(f"Connecting to {url.hostname}:{url.port}...", flush=True)
        hintAt = time.time() + 5 * 60
        while (attempt := quietly(self.args + ["true"])).returncode:
            reason = (attempt.stderr.strip().splitlines() or ["no answer"])[-1]
            print(f"  not yet: {reason}", flush=True)
            if time.time() > hintAt:
                hintAt = float("inf")
                print(f"  Still nothing after 5 minutes, the machine is probably broken. Check: vastai logs {instanceId}\n"
                      '  "Temporary failure resolving" there = it has no internet: Ctrl+C, '
                      "py -3.13 vast_app.py destroy --force (if it never trained), then rent another", flush=True)
            if time.time() > deadline:
                raise SystemExit(f"Can't SSH into instance {instanceId}: {' '.join(self.args)}\n"
                                 '  If its log at cloud.vast.ai repeats "ssh: command not found", the image or host is '
                                 f"broken: py -3.13 vast_app.py destroy --force, then rent with {config.IMAGE}")
            time.sleep(POLL_S)

    def run(self, command, input=None, capture=False):
        stdin = {"stdin": subprocess.DEVNULL} if input is None else {"input": input}  # See quietly()
        run = subprocess.run(self.args + [command], capture_output=capture, **stdin)
        if run.returncode:
            raise RuntimeError(f"Remote command failed ({run.returncode}): {command.splitlines()[0]}"
                               + (f"\n{run.stderr.decode(errors='replace')}" if capture else ""))
        return run.stdout.decode(errors="replace") if capture else ""

    def state(self):
        """"training", "saved", "finished", "failed" or "idle"."""
        return self.run(
            f'cd {REMOTE} 2>/dev/null || {{ echo idle; exit; }}; '
            'if [ -f train.exit ]; then cat train.exit; '
            'elif [ -f train.pid ] && grep -q vast_app /proc/$(cat train.pid)/cmdline 2>/dev/null; then echo training; '
            'elif [ -f train.pid ]; then echo failed; else echo idle; fi', capture=True).strip()

    def checkpoints(self):
        """Newest complete save (or None) and which extra folders exist."""
        names = self.run(f'cd {REMOTE}/checkpoints 2>/dev/null || exit 0; '
                         'for d in *; do case $d in *[!0-9]*) [ -d "$d" ] && echo "$d";; '
                         '*) [ -f "$d/models.pt" ] && echo "$d";; esac; done', capture=True).split()
        newest = max((int(n) for n in names if n.isdigit()), default=None)
        return newest, [n for n in EXTRA_FOLDERS if n in names]

    def upload(self, base, paths, dest, skip=lambda name: False):
        proc = subprocess.Popen(self.args + [f"mkdir -p {dest} && tar xzf - -C {dest}"], stdin=subprocess.PIPE)
        with tarfile.open(fileobj=proc.stdin, mode="w|gz", compresslevel=1) as tar:
            for path in paths:
                tar.add(base / path, arcname=path, filter=lambda t: None if skip(t.name) else t)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Upload failed")

    def download(self, names, dest):
        command = f"cd {REMOTE}/checkpoints && tar cf - " + " ".join(map(shlex.quote, names))
        proc = subprocess.Popen(self.args + [command], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            tar.extractall(dest, filter="data")  # The host isn't ours: nothing may land outside dest
        proc.stdout.read()
        if proc.wait():
            raise RuntimeError("Download failed")


def skipBuilt(name):
    parts = name.split("/")
    return "target" in parts or "__pycache__" in parts or name.endswith((".pyc", ".pyd", ".pdb", ".so"))


def codePaths():
    paths = ["main.py", "vast_app.py", "vast_config.py", "requirements.txt", "CMakeLists.txt",
             "learn", "sim", "RocketSim/Cargo.toml", "RocketSim/README.md", "RocketSim/src"]
    for folder in config.UPLOAD_FOLDERS:
        if not (ROOT / folder).is_dir():
            raise SystemExit(f'"{folder}" not found (vast_config.UPLOAD_FOLDERS)')
        paths.append(folder)
    weights = [f"GalactusV2/rlbot/{n}" for n in ("SHARED_HEAD.lt", "POLICY.lt")]
    return paths + [w for w in weights if (ROOT / w).is_file()]


def localCheckpoints():
    return ROOT / config.LOCAL_CHECKPOINTS


def newestLocal():
    folder = localCheckpoints()
    if not folder.is_dir():
        return None
    saves = [int(p.name) for p in folder.iterdir() if p.name.isdigit() and (p / "models.pt").is_file()]
    return max(saves, default=None)


def describe(timesteps):
    return "none" if timesteps is None else f"{timesteps:,} steps"


# Only swapped in once everything arrived. Nothing is deleted, replaced folders move to the backup
def swapIn(folder, incoming, names, newest):
    for name in names:
        required = incoming / name / "models.pt" if name.isdigit() else incoming / name
        if not required.exists():
            raise RuntimeError(f'"{name}" didn\'t arrive completely, local checkpoints are unchanged')
    folder.mkdir(parents=True, exist_ok=True)
    replaced = [p for p in folder.iterdir() if p.name in names or (p.name.isdigit() and int(p.name) > newest)]
    if replaced:
        backup = folder.parent / f"{folder.name}.backup-{time.time_ns()}"
        backup.mkdir()
        for p in replaced:
            shutil.move(str(p), str(backup / p.name))
        print(f"Moved the replaced local folders to {backup}")
    for name in names:
        shutil.move(str(incoming / name), str(folder / name))
    incoming.rmdir()


def pull(remote, force=False, newestOnly=False):
    newest, extras = remote.checkpoints()
    if newest is None:
        print("The instance has no checkpoint yet")
        return
    local = newestLocal()
    if local is not None and local > newest and not force:
        raise RuntimeError(f"This computer is ahead ({describe(local)}, Vast {describe(newest)}). "
                           "py -3.13 vast_app.py pull --force  takes Vast's and backs the local saves up")
    if newestOnly and local == newest:
        return
    folder = localCheckpoints()
    incoming = folder.parent / f"{folder.name}.incoming-{time.time_ns()}"
    incoming.mkdir(parents=True)
    names = [str(newest)] + ([] if newestOnly else extras)
    print(f"\nDownloading {', '.join(names)}...", flush=True)
    try:
        remote.download(names, incoming)
        swapIn(folder, incoming, names, newest)
    finally:
        shutil.rmtree(incoming, ignore_errors=True)
    print(f"{folder} is at {describe(newest)}", flush=True)


def destroy(instanceId):
    out = vast("destroy", "instance", str(instanceId))
    if any(i["id"] == instanceId for i in vastJson("show", "instances")):
        raise SystemExit(f"Instance {instanceId} still exists, destroy it at cloud.vast.ai. vastai said:\n{out}")
    (KEY.parent / f"vast_known_hosts_{instanceId}").unlink(missing_ok=True)
    print(f"Destroyed instance {instanceId}, billing has ended")


# Downloads everything, then ends the rental. Nothing is destroyed unless the download worked
def finish(remote, state):
    pull(remote)
    if state == "failed":
        remote.run(f"tail -n 200 {REMOTE}/train.log", capture=False)
        stopInstance(remote.id)
        print("Training failed (log above). Fix it and train again, or: py -3.13 vast_app.py destroy")
        return
    if input("Destroy the instance? n only stops it, which keeps billing for storage [Y/n]: ").strip().lower() == "n":
        stopInstance(remote.id)
    else:
        destroy(remote.id)


def saveAndFinish(remote):
    state = remote.state()
    if state == "training":
        print("Saving and stopping after this iteration...", flush=True)
        remote.run(f"kill -TERM $(cat {REMOTE}/train.pid)")
        while (state := remote.state()) == "training":
            time.sleep(5)
    finish(remote, state)


def watch(remote):
    print("\nTraining. Ctrl+C saves, downloads and ends the rental; closing the terminal leaves it running.\n")
    tail = subprocess.Popen(remote.args + [f"tail -n 40 -F {REMOTE}/train.log"], stdin=subprocess.DEVNULL)
    synced = time.time()
    try:
        while True:
            time.sleep(POLL_S)
            try:
                state = remote.state()
                if state == "training" and time.time() - synced > config.SYNC_MINUTES * 60:
                    synced = time.time()
                    pull(remote, newestOnly=True)
            except (RuntimeError, OSError, tarfile.TarError) as e:
                print(f"vast_app: can't reach the instance, retrying ({e})", flush=True)
                info = findInstance()
                if info is None or info.get("intended_status") == "stopped":
                    raise SystemExit("The instance was stopped or destroyed (check cloud.vast.ai for your balance)")
                continue
            if state != "training":
                break
            if tail.poll() is not None:
                tail = subprocess.Popen(remote.args + [f"tail -n 5 -F {REMOTE}/train.log"], stdin=subprocess.DEVNULL)
    except KeyboardInterrupt:
        tail.kill()
        saveAndFinish(remote)
        return
    finally:
        tail.kill()
    if state == "saved":
        print("Stopped from another terminal, which handles the download")
    else:
        state = "failed" if state == "idle" else state  # It never got going
        print(f"\nTraining {state}")
        finish(remote, state)


def train(force):
    paths = codePaths()  # Fails before renting
    instance = findInstance() or adopt()
    publicKey = ensureKey()
    if instance is None:
        # On the account before renting, so the new machine gets it. Fails harmlessly when already there
        subprocess.run([shutil.which("vastai"), "create", "ssh-key", publicKey],
                       stdin=subprocess.DEVNULL, capture_output=True)
    instanceId = instance["id"] if instance else rent()
    try:
        remote = Remote(instanceId)
        if remote.state() == "training":
            print("Already training")
            return watch(remote)

        newest, _ = remote.checkpoints()
        local = newestLocal()
        if newest is not None and local is not None and local > newest and not force:
            raise SystemExit(f"This computer is ahead ({describe(local)}, Vast {describe(newest)}).\n"
                             "  py -3.13 vast_app.py train --force  replaces Vast's checkpoints with yours")

        print("Uploading code...", flush=True)
        # A finished run's self-stop may still be counting down
        remote.run(f"cd {REMOTE} 2>/dev/null || exit 0; "
                   "[ -f train.pid ] && grep -q vast_app /proc/$(cat train.pid)/cmdline 2>/dev/null && kill -9 $(cat train.pid); "
                   "rm -rf learn sim RocketSim/src train.pid train.exit")
        remote.upload(ROOT, paths, REMOTE, skipBuilt)

        if local is not None and (newest is None or local > newest):
            folder = localCheckpoints()
            names = [str(local)] + [n for n in EXTRA_FOLDERS if (folder / n).is_dir()]
            print(f"Uploading checkpoint {describe(local)}...", flush=True)
            remote.run(f"rm -rf {REMOTE}/checkpoints {REMOTE}/checkpoints.part")
            remote.upload(folder, names, f"{REMOTE}/checkpoints.part")
            remote.run(f"mv {REMOTE}/checkpoints.part {REMOTE}/checkpoints")  # Never half a checkpoint
        else:
            print("Continuing from the instance's checkpoint" if newest is not None else "Starting a new model")

        wandbKey = os.environ.get("WANDB_API_KEY")
        if wandbKey:
            remote.run("umask 077; cat > ~/.wandb_key", input=wandbKey.encode())
        else:
            print("WANDB_API_KEY isn't set here: wandb runs offline on the instance")

        print("Setting up and building (several minutes on a new instance)...", flush=True)
        remote.run("bash -s", input=SETUP.encode())

        threads = config.ENV_THREADS or max(1, int(remote.info.get("cpu_cores_effective") or config.MIN_CPUS))
        # "cd ... &&" before the "&" would leave a subshell holding the SSH session open
        remote.run(f"cd {REMOTE} || exit 1; setsid nohup {VENV}/bin/python -u vast_app.py remote "
                   f"--threads {threads} --instance {instanceId} > train.log 2>&1 < /dev/null & "
                   "for i in $(seq 60); do [ -f train.pid ] && break; sleep 1; done")
        watch(remote)
    except BaseException:
        print(f"\nvast_app: instance {instanceId} may still be running and billing.\n"
              "  py -3.13 vast_app.py status | train | stop | destroy", flush=True)
        raise


def status():
    instance = findInstance()
    print(f"This computer: {describe(newestLocal())}  ({localCheckpoints()})")
    if instance is None:
        print(f'Vast: no instance for run "{config.RUN_NAME}"')
        return
    print(f"Vast: instance {instance['id']}, {instance.get('actual_status')}, ${instance.get('dph_total', 0):.3f}/hour")
    if instance.get("actual_status") == "running":
        remote = Remote(instance["id"])
        print(f"  {remote.state()}, checkpoint {describe(remote.checkpoints()[0])}")


def cli():
    parser = argparse.ArgumentParser(description="Train on Vast.ai, settings in vast_config.py")
    parser.add_argument("command", choices=["train", "stop", "status", "pull", "destroy", "remote"])
    parser.add_argument("--force", action="store_true", help="train/pull: replace the other side, destroy: don't download")
    parser.add_argument("--threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--instance", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.command == "remote":
        remoteTrain(args.threads, args.instance)
    elif args.command == "train":
        train(args.force)
    elif args.command == "status":
        status()
    elif args.command == "stop":
        saveAndFinish(Remote(requireInstance()["id"]))
    elif args.command == "pull":
        pull(Remote(requireInstance()["id"]), args.force)
    else:
        instanceId = requireInstance()["id"]
        if not args.force:
            remote = Remote(instanceId)
            if remote.state() == "training":
                raise SystemExit("It's training: py -3.13 vast_app.py stop")
            pull(remote)
        if input(f"Destroy instance {instanceId} and everything on it? [y/N]: ").strip().lower() == "y":
            destroy(instanceId)


if __name__ == "__main__":
    cli()
