# Bradley-Terry ratings on the Elo scale: P(a beats b) = 1 / (1 + 10^((Rb - Ra) / 400)),
# with all ratings fitted jointly by maximum likelihood over every recorded result
import numpy as np

_SCALE = np.log(10) / 400  # Elo points -> natural log-odds
_MAX_STEP = 400  # Elo points per Newton step


# results: {"a-b": [winsOfA, winsOfB]} between nodes 0..numNodes-1 (time-ordered).
# Node 0 is pinned at anchor. Consecutive nodes also play priorGames virtual games
# split evenly: that keeps unbeaten nodes finite and ties in nodes without games.
# Returns (ratings, covariance of the ratings in Elo^2)
def fit(results, numNodes, anchor=0.0, priorGames=2.0):
    assert priorGames > 0, "priorGames must be positive: it keeps the fit finite and connected"
    chain = np.arange(numNodes - 1)
    pairs = np.array([[int(n) for n in key.split("-")] for key in results], int).reshape(-1, 2)
    wins = np.array(list(results.values()), float).reshape(-1, 2)
    a = np.concatenate([pairs[:, 0], chain])
    b = np.concatenate([pairs[:, 1], chain + 1])
    prior = np.full((len(chain), 2), priorGames / 2)
    wins = np.concatenate([wins, prior])
    games = wins.sum(1)

    def loss(r):
        d = _SCALE * (r[a] - r[b])
        return np.sum(wins[:, 0] * np.logaddexp(0, -d) + wins[:, 1] * np.logaddexp(0, d))

    def derivatives(r):
        p = np.exp(-np.logaddexp(0, -_SCALE * (r[a] - r[b])))
        g = _SCALE * (games * p - wins[:, 0])
        w = _SCALE ** 2 * games * p * (1 - p)
        grad = np.zeros(numNodes)
        np.add.at(grad, a, g)
        np.add.at(grad, b, -g)
        hess = np.zeros((numNodes, numNodes))
        np.add.at(hess, (a, a), w)
        np.add.at(hess, (b, b), w)
        np.add.at(hess, (a, b), -w)
        np.add.at(hess, (b, a), -w)
        return grad[1:], hess[1:, 1:]  # Node 0 is fixed

    r = np.full(numNodes, float(anchor))
    cov = np.zeros((numNodes, numNodes))
    if numNodes < 2:
        return r, cov
    current = loss(r)
    for _ in range(200):
        grad, hess = derivatives(r)
        step = np.linalg.solve(hess, -grad)
        biggest = np.abs(step).max()
        if biggest < 1e-4:
            break
        step *= min(1.0, _MAX_STEP / biggest)
        # Backtrack until the likelihood actually improves
        scale = 1.0
        while scale > 1e-6:
            trial = r.copy()
            trial[1:] += scale * step
            trialLoss = loss(trial)
            if trialLoss <= current:
                break
            scale /= 2
        else:
            break  # No improvement left at floating-point precision
        r, current = trial, trialLoss
    cov[1:, 1:] = np.linalg.inv(derivatives(r)[1])
    return r, cov
