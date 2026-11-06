# Single arena, ball placed away from the car: how many steps until NoTouch(15) truncation?
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sim

sim.init(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collision_meshes"), silent=True)


class ParkMutator:
    pass  # not needed, we just don't give the env a mutator and set states via kickoff


env = sim.Env(sim.GameMode.soccar, playersPerTeam=1)
env.terminals = [sim.NoTouchCondition(15)]
env.obsBuilder = sim.AdvancedObs()
env.actionParser = sim.LookupTableAction()
env.mutator = sim.KickoffMutator()  # ball at center; car will idle so no touch

envSet = sim.EnvSet([env], 8, 7, False)
for trial in range(3):
    steps = 0
    while True:
        envSet.reset()
        envSet.stepFirstHalf()
        envSet.stepSecondHalf(np.zeros(2, np.int32))  # do nothing actions
        steps += 1
        if envSet.terminals[0] != 0:
            break
    print(f"trial {trial}: terminal after {steps} steps ({steps * 8 / 120:.2f}s sim), type={envSet.terminals[0]}")
