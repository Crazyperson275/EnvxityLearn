# Bradley-Terry skill ratings and the early stop that reads them, on synthetic results.
# Run with the Python313 exe:
#
#   python bench/bradley_terry_check.py
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learn.bradleyterry import fit  # noqa: E402
from learn.earlystop import EarlyStopConfig, EarlyStopper  # noqa: E402
from learn.metrics import Report  # noqa: E402
from learn.versions import PolicyVersions, SkillTrackerConfig  # noqa: E402


def expectedWins(ra, rb, games):
    p = 1 / (1 + 10 ** ((rb - ra) / 400))
    return [games * p, games * (1 - p)]


# Recovers known ratings (exact expected results, nearly no prior)
truth = [100, 220, 180, 600, 640]
results = {f"{a}-{b}": expectedWins(truth[a], truth[b], 1000)
           for a in range(5) for b in range(a + 1, 5)}
ratings, cov = fit(results, 5, anchor=100, priorGames=1e-6)
assert np.allclose(ratings, truth, atol=0.1), ratings
assert ratings[0] == 100 and cov[0, 0] == 0 and np.all(np.diag(cov)[1:] > 0)

# Result order doesn't matter
again, _ = fit(dict(reversed(list(results.items()))), 5, anchor=100, priorGames=1e-6)
assert np.allclose(ratings, again)

# Unbeaten nodes and nodes without games stay finite and ordered
ratings, cov = fit({"0-1": [0, 500], "3-4": [0, 100000]}, 7)
assert np.all(np.isfinite(ratings)) and np.all(np.isfinite(cov)), ratings
assert np.all(np.diff(ratings) >= -1e-3) and ratings[1] > 500, ratings
assert fit({}, 1)[0].tolist() == [0]
assert fit({}, 3, anchor=50)[0].tolist() == [50, 50, 50]


def makeVersions():
    v = PolicyVersions.__new__(PolicyVersions)  # No Learner needed for the rating state
    v.skill, v.versions, v.curRatings = SkillTrackerConfig(), [], {}
    v.liveNode, v.results, v.anchors, v.fits = 0, {}, {}, {}
    return v


def play(v, oldNode, wins, losses):
    for won, count in ((True, wins), (False, losses)):
        for _ in range(count):
            v.recordGoal("1v1", oldNode, won)
    v.refit()


# History survives the JSON round trip through a checkpoint's stats.json
v = makeVersions()
v.liveNode = 1
play(v, 0, 30, 10)
assert v.liveGames("1v1") == 40 and v.curRatings["1v1"] > 100
w = makeVersions()
w.loadSkillState(json.loads(json.dumps({"skillRatings": v.curRatings, "skillHistory": v.skillState()})))
w.refit()
assert w.curRatings == v.curRatings

# An online-Elo save only hands over its scale
w = makeVersions()
w.loadSkillState({"skillRatings": {"1v1": 800.0}})
w.liveNode = 3
play(w, 0, 5, 5)
assert w.fits["1v1"][0][0] == 800

# Early stop
with tempfile.TemporaryDirectory() as folder:
    cfg = EarlyStopConfig(enabled=True, patienceSteps=1000)
    es = EarlyStopper(cfg, os.path.join(folder, "best"))
    report = Report()
    report["Rating/1v1"] = 0
    v = makeVersions()
    v.liveNode = 1
    play(v, 0, 200, 200)
    es.onIteration(report, 100, v)
    assert es.modes["1v1"]["bestNode"] == 1 and es.bestDue
    es.bestDue = False

    # A few lucky goals in a fresh period are not an improvement
    v.liveNode = 2
    for step in (200, 300):
        play(v, 1, 2, 0)
        es.onIteration(report, step, v)
    assert es.modes["1v1"]["bestNode"] == 1 and es.modes["1v1"]["streak"] == 0

    # No new games: not a second reading
    play(v, 1, 600, 200)
    es.onIteration(report, 400, v)
    es.onIteration(report, 450, v)
    assert es.modes["1v1"]["streak"] == 1 and not es.bestDue

    # A clear, confirmed gain is
    play(v, 1, 60, 20)
    es.onIteration(report, 500, v)
    assert es.modes["1v1"]["bestNode"] == 2 and es.bestDue and not es.stopDue

    # State round trip, then patience runs out
    saved = json.loads(json.dumps(es.state()))
    es.restore(saved, 600)
    assert es.lastImprovementSteps == 500
    es.onIteration(report, 1500, v)
    assert es.stopDue
    assert "step 500" in es.stopBanner(1500)

    es.restore({"modes": {"1v1": {"ema": 1, "best": 1}}, "lastImprovementSteps": 5}, 600)
    assert es.modes == {} and es.lastImprovementSteps is None

print("ALL PASSED")
