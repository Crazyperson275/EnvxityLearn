# Graphs that sample share torch's CUDA generator, and on torch 2.11 drawing from it while another
# thread captures a graph raises "Offset increment outside graph capture". Newer torch doesn't, so
# instead of provoking the race this checks that every draw waits for GRAPH_CAPTURE_LOCK.
# Needs CUDA. Run from the project root with the Python313 exe.
import os
import sys
import threading

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learn.actors import GRAPH_CAPTURE_LOCK, StaticPolicy, makeActorFor
from learn.ppo import randomOrder


def main():
    if not torch.cuda.is_available():
        sys.exit("graph_race_check needs CUDA")
    device = torch.device("cuda")
    models = {"policy": nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 8)).to(device)}
    actor = makeActorFor(StaticPolicy(models, device, True, 1.0), 16, 32, 8)
    obs = torch.rand(16, 32).numpy()
    masks = torch.ones(16, 8, dtype=torch.uint8).numpy()

    for name, draw in (("graph replay", lambda: actor(obs, masks)), ("randomOrder", lambda: randomOrder(100, device))):
        finished = threading.Event()
        thread = threading.Thread(target=lambda: (draw(), finished.set()), daemon=True)
        with GRAPH_CAPTURE_LOCK:  # Stands in for a capture on this thread
            thread.start()
            assert not finished.wait(1), f"{name} ran during a capture"
        assert finished.wait(30), f"{name} never finished"
    print("graph_race_check: OK")


if __name__ == "__main__":
    main()
