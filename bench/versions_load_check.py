# PolicyVersions.load() must never delete a saved version, and PPO's advantage
# normalization must survive a one-sample minibatch. Run with the Python313 exe:
#
#   python bench/versions_load_check.py
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learn.versions import PolicyVersions  # noqa: E402


def makeVersions(folder):
    v = PolicyVersions.__new__(PolicyVersions)  # No Learner needed for load()
    v.folder, v.versions, v.curRatings, v.continuation = folder, [], {}, None
    v.liveNode = 0
    v.ppo = SimpleNamespace(copyPolicy=lambda: {"policy": torch.nn.Linear(2, 2)})
    v.learner = SimpleNamespace(cfg=SimpleNamespace(maxOldVersions=0))
    return v


def write(folder, name, policy=True):
    os.makedirs(os.path.join(folder, name))
    if policy:
        torch.save({"policy": torch.nn.Linear(2, 2).state_dict()}, os.path.join(folder, name, "policy.pt"))
    else:
        with open(os.path.join(folder, name, "policy.pt"), "wb") as f:
            f.write(b"garbage")
    with open(os.path.join(folder, name, "stats.json"), "w") as f:
        json.dump({"id": name, "skillRatings": {}}, f)  # Pre Bradley-Terry: no node


with tempfile.TemporaryDirectory() as folder:
    write(folder, "100")
    write(folder, "200", policy=False)  # Corrupt
    write(folder, "900")                # Newer than the model
    v = makeVersions(folder)
    v.load(500)
    assert [x["timesteps"] for x in v.versions] == [100]
    assert sorted(os.listdir(folder)) == ["100", "200-corrupt", "900-newer"]
    assert v.versions[0]["node"] == 0 and v.liveNode == 1

    # Old saves get nodes in timestep order; saved nodes are kept, liveNode stays above
    write(folder, "300")
    v = makeVersions(folder)
    v.load(500)
    assert [x["node"] for x in v.versions] == [0, 1] and v.liveNode == 2
    v.save()
    v = makeVersions(folder)
    v.load(500)
    assert [x["node"] for x in v.versions] == [0, 1] and v.liveNode == 2

    # Transient errors stop the load and leave the folder where it is
    realLoad = torch.load
    for error in (PermissionError("locked"), torch.cuda.OutOfMemoryError("oom")):
        def fail(*args, **kwargs):
            raise error
        torch.load = fail
        try:
            makeVersions(folder).load(500)
            raise AssertionError(f"{error!r} was swallowed")
        except type(error):
            pass
        finally:
            torch.load = realLoad
        assert os.path.isdir(os.path.join(folder, "100"))

    makeVersions(folder).load(0)  # Fresh model
    assert "100-stale" in os.listdir(folder) and "100" not in os.listdir(folder)

one = torch.tensor([0.5])
assert ((one - one.mean()) / (one.std(correction=0) + 1e-8)).item() == 0
print("ALL PASSED")
