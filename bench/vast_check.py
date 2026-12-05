# Checks vast_app.py without renting anything: a local bash (WSL on Windows) stands in for SSH, so
# the real upload, download, state and checkpoint-swap code runs. Vast itself isn't touched.
# Run with the Python313 exe from the project root.
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import vast_app

SHELL = ["wsl", "-e", "bash", "-c"] if sys.platform == "win32" else ["bash", "-c"]


def save(folder, name):
    (folder / name).mkdir(parents=True)
    (folder / name / "models.pt").write_text(name)


# The rented machine's side, with a stand-in for main.py: the wrapper must apply the overrides and
# turn SIGTERM into a requested save
def checkRemoteTrain():
    import signal
    import types
    import torch
    from learn import LearnerConfig

    seen = {}

    class FakeLearner:
        def __init__(self, makeEnv, cfg):
            seen["cfg"] = cfg

    def fakeMain():
        learner = stub.Learner(None, LearnerConfig())
        signal.raise_signal(signal.SIGTERM)
        assert learner.quitEvent.is_set()

    stub = types.SimpleNamespace(Learner=FakeLearner, main=fakeMain)
    folder = Path(tempfile.mkdtemp())
    previous, cwd, handler = vast_app.ROOT, os.getcwd(), signal.getsignal(signal.SIGTERM)
    sys.modules["main"] = stub
    vast_app.ROOT = folder
    torch.cuda.get_device_name = lambda *_: "fake GPU"
    try:
        vast_app.remoteTrain(4, 1)
        assert (folder / "train.exit").read_text() == "saved"
        assert seen["cfg"].tsPerBackup == 0 and seen["cfg"].checkpointFolder == "checkpoints"
    finally:
        os.chdir(cwd)
        vast_app.ROOT = previous
        signal.signal(signal.SIGTERM, handler)
        shutil.rmtree(folder, ignore_errors=True)


# A website-rented machine is found, labelled on request and left alone otherwise
def checkAdopt():
    account = [{"id": 1, "label": "other run"}, {"id": 2, "label": None, "gpu_name": "RTX 5090"}]

    def fakeVastJson(*args):
        return [dict(i) for i in account]

    def fakeVast(*args):
        assert args[:2] == ("label", "instance")
        next(i for i in account if str(i["id"]) == args[2])["label"] = args[3]
        return ""

    real = vast_app.vast, vast_app.vastJson
    vast_app.vast, vast_app.vastJson = fakeVast, fakeVastJson
    try:
        vast_app.input = lambda *_: ""
        assert vast_app.adopt() is None and account[1]["label"] is None
        vast_app.input = lambda *_: "1"
        assert vast_app.adopt()["id"] == 2 and account[1]["label"] == vast_app.LABEL
        assert account[0]["label"] == "other run"
    finally:
        vast_app.vast, vast_app.vastJson = real
        del vast_app.input


def main():
    checkRemoteTrain()
    checkAdopt()
    if subprocess.run(SHELL + ["true"], capture_output=True).returncode:
        sys.exit("vast_check needs bash (WSL on Windows)")
    remoteDir = f"/tmp/vast_check_{uuid.uuid4().hex}"
    local = Path(tempfile.mkdtemp())
    vast_app.REMOTE = remoteDir
    vast_app.localCheckpoints = lambda: local / "checkpoints"
    remote = object.__new__(vast_app.Remote)
    remote.args = SHELL
    try:
        assert remote.state() == "idle"
        assert remote.checkpoints() == (None, [])

        # Code upload: sources arrive, build outputs don't
        remote.upload(vast_app.ROOT, vast_app.codePaths(), remoteDir, vast_app.skipBuilt)
        listing = remote.run(f"cd {remoteDir} && find . -type f", capture=True)
        for needed in ("./main.py", "./sim/rocketsim/bridge.rs", "./RocketSim/README.md", "./learn/learner.py"):
            assert needed in listing.split("\n"), needed
        assert "/target/" not in listing and ".pyd" not in listing and "__pycache__" not in listing
        remote.run("bash -n", input=vast_app.SETUP.encode())

        remote.run(f"cd {remoteDir} && echo $$ > train.pid")
        assert remote.state() == "failed"  # A pid that's gone, with no exit file
        remote.run(f"echo saved > {remoteDir}/train.exit")
        assert remote.state() == "saved"

        # Checkpoint round trip: an unfinished save is ignored, newer local ones are protected
        source = local / "source"
        save(source, "100")
        save(source, "best")
        remote.upload(source, ["100", "best"], f"{remoteDir}/checkpoints")
        remote.run(f"mkdir {remoteDir}/checkpoints/200")
        assert remote.checkpoints() == (100, ["best"])
        vast_app.pull(remote)
        folder = local / "checkpoints"
        assert (folder / "100" / "models.pt").read_text() == "100" and (folder / "best").is_dir()
        save(folder, "300")
        try:
            vast_app.pull(remote)
            raise AssertionError("pull overwrote a newer local save")
        except RuntimeError:
            pass
        assert (folder / "300").is_dir()
        vast_app.pull(remote, force=True)
        assert not (folder / "300").exists()
        assert list(local.glob("checkpoints.backup-*/300/models.pt"))
        assert not list(local.glob("checkpoints.incoming-*"))

        # A failed download changes nothing
        try:
            remote.download(["missing"], local)
            raise AssertionError("download of a missing folder succeeded")
        except (RuntimeError, OSError, vast_app.tarfile.TarError):
            pass
    finally:
        subprocess.run(SHELL + [f"rm -rf {remoteDir}"])
        shutil.rmtree(local, ignore_errors=True)
    print("vast_check: OK")


if __name__ == "__main__":
    main()
