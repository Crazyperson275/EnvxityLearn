# Training-shaped env stepping that build_pgo.bat records the C++ profile from: main.py's games
# (1v1 mostly, some 2v2/3v3), random actions held a few steps and biased toward ground driving
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
# The instrumented module needs pgort140.dll, which sits next to cl.exe
os.add_dll_directory(os.path.dirname(shutil.which("cl")))

import sim  # noqa: E402
import main  # noqa: E402

sim.init("collision_meshes", True)
for ppt, steps in ((1, 3000), (2, 600), (3, 600)):
	envs = []
	for i in range(128):
		env = main.makeEnv(i)
		if ppt != 1:
			other = sim.Env(sim.GameMode.soccar, playersPerTeam=ppt)
			other.rewards, other.terminals, other.obsBuilder, other.actionParser, other.mutator = \
				env.rewards, env.terminals, env.obsBuilder, env.actionParser, env.mutator
			env = other
		envs.append(env)
	envSet = sim.EnvSet(envs, 4, 3)
	rng = np.random.default_rng(ppt)
	ground = np.arange(envSet.numActions) < 24  # LookupTableAction lists the ground actions first
	held = np.zeros(envSet.numPlayers, np.int32)
	for _ in range(steps):
		envSet.reset()
		mask = envSet.actionMasks > 0
		score = rng.random(mask.shape) * mask
		score[rng.random(envSet.numPlayers) < 0.6] *= np.where(ground, 1.0, 1e-3)
		change = (rng.random(envSet.numPlayers) < 0.25) | ~mask[np.arange(envSet.numPlayers), held]
		held = np.where(change, score.argmax(1), held).astype(np.int32)
		envSet.stepFirstHalf()
		envSet.stepSecondHalf(held)
	print(f"profiled {ppt}v{ppt}", flush=True)
