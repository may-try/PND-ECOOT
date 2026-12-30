"""COOT (the MATLAB comparison's mislabeled COA column), not a separate COA.

Keep sequential follower moves, associated-leader swaps and sequential global
record leader proposals. Initialization is iteration 1: N*iterations evaluations.
Only fixed follower/initial populations batch; leader proposals stay sequential.
Source internal convergence can lag the wrapper's best of all evaluated points.
"""
import numpy as np
from .common import evaluate_rows


def COOT(population_size, iterations, lower_bound, upper_bound, evaluate,
         initial_position, rng, convergence, diagnostics):
    d = lower_bound.size
    nl = int(np.ceil(.1*population_size)); nf = population_size-nl
    followers = initialize(nf,lower_bound,upper_bound,initial_position,rng)
    leaders = initialize(nl,lower_bound,upper_bound,None,rng)
    ff = evaluate_rows(followers, evaluate)
    lf = evaluate_rows(leaders, evaluate)
    k = int(np.argmin(np.r_[ff,lf]))
    best = np.vstack((followers,leaders))[k].copy(); score = float(np.r_[ff,lf][k])
    convergence.append(score)
    for t in range(2,iterations+1):
        B, A = 2-t/iterations, 1-t/iterations
        for i in range(nf):
            if rng.random() < .5:
                R, R1 = -1+2*rng.random(), rng.random()
            else:
                R, R1 = -1+2*rng.random(d), rng.random(d)
            k = (i+1)%nl
            if rng.random() < .5:
                followers[i] = 2*R1*np.cos(2*np.pi*R)*(leaders[k]-followers[i])+leaders[k]
            elif rng.random() < .5 and i != 0:
                followers[i] = .5*(followers[i]+followers[i-1])
            else:
                Q = lower_bound+rng.random(d)*(upper_bound-lower_bound)
                followers[i] += A*R1*(Q-followers[i])
            followers[i] = clip(followers[i],lower_bound,upper_bound)
        # Moves are complete before any swaps; their pure fitness may batch.
        follower_values = evaluate_rows(followers, evaluate)
        for i in range(nf):
            ff[i] = follower_values[i]; k = (i+1)%nl
            if ff[i] < lf[k]:
                temp, tempf = leaders[k].copy(), lf[k]
                leaders[k], lf[k] = followers[i], ff[i]
                followers[i], ff[i] = temp, tempf
        for i in range(nl):
            if rng.random() < .5:
                R, R3 = -1+2*rng.random(), rng.random()
            else:
                R, R3 = -1+2*rng.random(d), rng.random(d)
            sign = 1 if rng.random() < .5 else -1
            candidate = clip(B*R3*np.cos(2*np.pi*R)*(best-leaders[i])+sign*best,lower_bound,upper_bound)
            f = evaluate(candidate)
            if f < score:
                leaders[i], lf[i] = best, score
                score, best = f, candidate.copy()
        convergence.append(score)


def initialize(n, lo, hi, initial, rng):
    x = lo + rng.random((n, lo.size)) * (hi - lo)
    if initial is not None:
        x[0] = initial
    return x


def clip(x, lo, hi):
    # Undefined 0/0 proposals have no MATLAB-real feasible interpretation.
    # Use the interval midpoint only for NaN; infinities saturate at bounds.
    return np.clip(np.where(np.isnan(x), lo / 2 + hi / 2, x), lo, hi)
