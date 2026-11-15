# Unit tests for sim.gae's truncation-return bootstrap (sim/GAE.cpp): a truncated
# row must bootstrap its return from truncValues on BOTH scales - raw when
# returnStd == 0 (standardization off; multiplying by returnStd there used to
# zero the bootstrap) and converted back with returnStd when standardizing.
# Hand-computed expectations, gamma=0.5, lambda=1.
# Needs the built _sim. Usage: python tests/test_gae.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sim

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print(f"FAIL: {name}")


# 3 steps: running, truncated (bootstrap value 10), terminal goal
rews = np.array([1, 2, 4], np.float32)
terminals = np.array([0, 2, 1], np.int8)  # NOT_TERMINAL, TRUNCATED, NORMAL
values = np.array([0, 1, 2], np.float32)
truncValues = np.array([0, 10, 0], np.float32)
GAMMA, LAM = 0.5, 1.0

# Standardization off (returnStd == 0, the raw-binding sentinel). Returns stay on
# the raw scale; the truncated row bootstraps from truncValues AS-IS:
#   step 2: ret = 4                          adv = 4 - 2           = 2
#   step 1: ret = 2 + 0.5*10 = 7 (was 2 when the bootstrap was zeroed)
#           adv = (2 + 0.5*10) - 1           = 6
#   step 0: ret = 1 + 0.5*7  = 4.5
#           adv = (1 + 0.5*1) - 0 + 0.5*6    = 4.5
adv, ret, clip = sim.gae(rews, terminals, values, truncValues, GAMMA, LAM, 0, 0)
check("returnStd=0: returns bootstrap from truncValues",
      np.allclose(ret, [4.5, 7, 4]))
check("returnStd=0: advantages", np.allclose(adv, [4.5, 6, 2]))
check("returnStd=0: no clipping reported", clip == 0)

# The learner's "off" sentinel is 1 (learner.py passes 1 when returnStat is
# None), which must give the exact same numbers as 0
adv1, ret1, clip1 = sim.gae(rews, terminals, values, truncValues, GAMMA, LAM, 1, 0)
check("returnStd=1 matches returnStd=0 here",
      np.allclose(ret1, ret) and np.allclose(adv1, adv) and clip1 == 0)

# Standardization on (returnStd = 2): the advantage stream standardizes rewards
# (curReward = rews/2), the return stream converts the truncation value back to
# the raw scale (10*2 = 20):
#   step 2: adv = (4/2) - 2                  = 0        ret = 4
#   step 1: adv = (2/2 + 0.5*10) - 1         = 5        ret = 2 + 0.5*20 = 12
#   step 0: adv = (1/2 + 0.5*1) - 0 + 0.5*5  = 3.5      ret = 1 + 0.5*12 = 7
adv2, ret2, clip2 = sim.gae(rews, terminals, values, truncValues, GAMMA, LAM, 2, 0)
check("returnStd=2: advantages use the standardized scale", np.allclose(adv2, [3.5, 5, 0]))
check("returnStd=2: returns rescale the truncation value", np.allclose(ret2, [7, 12, 4]))

# Episodes must be complete: a non-terminal last row is rejected
try:
    sim.gae(rews, np.array([0, 1, 0], np.int8), values, truncValues, GAMMA, LAM, 0, 0)
    check("non-terminal last row raises", False)
except RuntimeError:
    check("non-terminal last row raises", True)

print(f"{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
