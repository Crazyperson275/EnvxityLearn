"""GalactusV2 (GalactusV2/) as an external opponent.

It brings its own obs (sim.GalactusObs, with ball prediction), its own weights (the
libtorch SHARED_HEAD.lt / POLICY.lt) and its own decision rate: tick skip 8 with an
action delay of 7, whatever the training env runs at. List the folder holding the two
.lt files in cfg.externalOpponents; it then joins the PFSP pool like any external.
"""
import hashlib
import os
import warnings

import numpy as np
import torch

import sim
from .ppo import ModelConfig, makeModel

FILES = ("SHARED_HEAD.lt", "POLICY.lt")
NAME = "GalactusV2"
OBS_SIZE = 258
NUM_ACTIONS = 90
MAX_TEAM_SIZE = 3
TICK_SKIP, ACTION_DELAY = 8, 7

# Index of the lookup table's no-input action, held until the first decision applies
NEUTRAL_ACTION = 8
# Its action mask differs from LookupTableAction's in one entry: the first aerial
# action (index 24) is never available
UNAVAILABLE_ACTION = 24


def isGalactusFolder(path):
    return os.path.isdir(path) and all(os.path.isfile(os.path.join(path, f)) for f in FILES)


def fileHash(path):
    digest = hashlib.sha256()
    for name in FILES:
        with open(os.path.join(path, name), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def loadModels(path, device):
    def config(layers):
        return ModelConfig(layerSizes=layers, activation="leakyRelu", layerNorm=True)

    models = {
        "sharedHead": makeModel(OBS_SIZE, config([1024, 1024])),
        "policy": makeModel(1024, config([1024] * 4), NUM_ACTIONS),
    }
    for name, file in zip(("sharedHead", "policy"), FILES):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # torch.jit.load: it's what reads C++ saves
            saved = torch.jit.load(os.path.join(path, file), map_location="cpu")
        models[name].load_state_dict(saved.state_dict())
        models[name].to(device).eval().requires_grad_(False)
    return models


# (decision period, send step) in env steps, or a ValueError if tickSkip/actionDelay
# can't reproduce GalactusV2's timing
def timing(tickSkip, actionDelay):
    wait = ACTION_DELAY - actionDelay
    if TICK_SKIP % tickSkip or wait < 0 or wait % tickSkip or wait // tickSkip >= TICK_SKIP // tickSkip:
        raise ValueError(
            f"{NAME} acts every {TICK_SKIP} ticks with a delay of {ACTION_DELAY}, which tickSkip "
            f"{tickSkip} / actionDelay {actionDelay} can't reproduce (use e.g. 4/3 or 8/7)")
    return TICK_SKIP // tickSkip, wait // tickSkip


# Per-player decision state, shared by every GalactusActor of one env set. GalactusV2
# decides every 8 ticks and its action lands 7 ticks after the obs it was chosen from.
# In env steps: decide on a fresh obs, and switch to that action sendStep steps later
class GalactusController:
    def __init__(self, envSet, playerGame):
        self.envSet = envSet
        self.playerGame = playerGame
        self.period, self.sendStep = timing(envSet.tickSkip, envSet.actionDelay)
        self.obsBuilder = sim.GalactusObs(MAX_TEAM_SIZE)
        self.held = np.full(envSet.numPlayers, NEUTRAL_ACTION, np.int32)
        self.pending = self.held.copy()
        self.players = np.zeros(0, np.int64)

    # The players GalactusV2 drives from now on; only those get its obs built
    def setPlayers(self, players):
        players = np.sort(np.asarray(players, np.int64))
        if np.array_equal(players, self.players):
            return
        new = np.setdiff1d(players, self.players)
        self.held[new] = self.pending[new] = NEUTRAL_ACTION
        self.players = players
        self.envSet.setAltObs(self.obsBuilder, players.tolist(), self.period)


# Drives playerIdx with GalactusV2. inner is the plain actor over its own obs; the obs
# collect() passes in is the training env's and gets ignored
class GalactusActor:
    def __init__(self, controller, inner, playerIdx):
        self.controller = controller
        self.inner = inner
        self.playerIdx = playerIdx
        self.logProbs = np.zeros(len(playerIdx), np.float32)  # Never trained on
        self.steps = None
        # Only graphed actors can join collect()'s batched launch/fetch
        if hasattr(inner, "launch"):
            self.launch = self._launch
            self.fetch = self._fetch

    def _inputs(self, masks):
        controller = self.controller
        # Snapshot now: stepSecondHalf() moves it on
        self.steps = controller.envSet.stepsSinceReset[controller.playerGame[self.playerIdx]]
        masks = masks.copy()
        masks[:, UNAVAILABLE_ACTION] = 0
        return controller.envSet.altObs[self.playerIdx], masks

    def _launch(self, obs, masks):
        self.inner.launch(*self._inputs(masks))

    def _fetch(self):
        return self._latch(self.inner.fetch()[0])

    def __call__(self, obs, masks):
        return self._latch(self.inner(*self._inputs(masks))[0])

    def _latch(self, decided):
        controller, players = self.controller, self.playerIdx
        phase = self.steps % controller.period
        # A new episode starts from no input, not from the last episode's action
        started = players[self.steps == 0]
        controller.held[started] = controller.pending[started] = NEUTRAL_ACTION
        fresh = phase == 0
        controller.pending[players[fresh]] = decided[fresh]
        send = players[phase == controller.sendStep]
        controller.held[send] = controller.pending[send]
        return controller.held[players], self.logProbs
