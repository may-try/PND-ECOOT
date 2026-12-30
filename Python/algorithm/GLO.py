"""Gray Langurs Optimizer; only independent evaluation stages are batched."""
from copy import deepcopy
import numpy as np
from .common import bound_position as clip, evaluate_rows


def _roulette(costs, rng):
    weights = abs(np.asarray(costs))
    r = rng.random()*weights.sum()
    return min(int(np.searchsorted(np.cumsum(weights),r,side='left')),len(weights)-1)


def _alpha(x,best,asf,t,total,lo,hi,rng):
    if rng.random() < .5:
        flight = 1/np.maximum(abs(rng.normal(size=x.size)),np.finfo(float).tiny)**(1/1.5)
        a = rng.uniform(-5,5)
        b = asf*max(1-t/total,.4)*(hi-lo)/30
        return x+a*b*flight
    mu = rng.uniform(-.1,.1,x.size)
    return x+(10-t/total)*mu*(x-best)


def _male(x,best,t,total,lo,hi,rng):
    C2 = 1+rng.normal()
    return x+max(.4,.9*(1-t/total))*(x-best)+C2*rng.normal()*(hi-lo)


def _child(members,nm,nf,asf,lo,hi,rng):
    mother = int(rng.integers(nm,max(nm+nf,2)))
    father = int(rng.integers(nm))
    fi = rng.normal(size=lo.size)*asf
    return fi*members[father][0]+(1-fi)*members[mother][0]+rng.normal(size=lo.size)*.05*asf*(hi-lo)


def GLO(population_size, iterations, lower_bound, upper_bound, evaluate,
        initial_position, rng, convergence, diagnostics):
    n, d = population_size, lower_bound.size
    x = lower_bound + rng.random((n,d)) * (upper_bound-lower_bound)
    if initial_position is not None:
        x[0] = initial_position
    fitness = evaluate_rows(x,evaluate)
    sol = [(row.copy(),float(value)) for row,value in zip(x,fitness)]
    sizes = [n//3,n//3,n-2*(n//3)]
    groups, start = [], 0
    for size in sizes:
        groups.append(sorted(sol[start:start+size],key=lambda v:v[1])); start += size
    alpha = [g[0] for g in groups]
    best = min(sol,key=lambda v:v[1])

    def accept(g,i,row,value):
        nonlocal best
        item = (row.copy(),float(value))
        if item[1] < groups[g][i][1]: groups[g][i] = item
        if item[1] < alpha[g][1]: alpha[g] = item
        if item[1] < best[1]: best = item

    def elitism(g,i,candidate):
        row = clip(candidate,lower_bound,upper_bound)
        accept(g,i,row,evaluate(row))

    def autonomy(random):
        for g in range(3):
            for j in range(len(groups[g])):
                scale = random.random()*(upper_bound-lower_bound)*np.exp(-20*(t/iterations)**2)
                flight = 1/np.maximum(abs(random.normal(size=d)),np.finfo(float).tiny)**(1/1.5)
                row = clip(groups[g][j][0]*scale*flight*.001,lower_bound,upper_bound)
                yield g,j,row

    for t in range(1,iterations+1):
        asf = .1+(1-t/iterations)**2*.9
        for g in range(3):
            members = groups[g]; size = len(members)
            nm = max(int(np.floor(.3*size)),1) if g==1 else 1
            nf = max(int(np.floor(.3*size)),1) if g==1 else int(np.floor(.4*size))
            for i in range(size):
                row = members[i][0]
                if i==0:
                    new = _alpha(row,best[0],asf,t,iterations,lower_bound,upper_bound,rng)
                elif g==2 or (g==1 and i<nm):
                    new = _male(row,best[0],t,iterations,lower_bound,upper_bound,rng)
                elif (g==0 and i<nf) or (g==1 and i<nm+nf):
                    mate = _roulette([v[1] for v in members[:nm]],rng)
                    new = row+rng.normal(size=d)*.8*asf*(members[mate][0]-row)
                else:
                    new = _child(members,nm,nf,asf,lower_bound,upper_bound,rng)
                elitism(g,i,new)
            groups[g].sort(key=lambda v:v[1])
        for g in range(3):
            removed = []
            for j in range(len(groups[g])):
                if rng.random() <= .05 and len(groups[g])>5:
                    destinations = [k for k in range(3) if k!=g]
                    target = destinations[int(rng.integers(2))]
                    groups[target].append(groups[g][j]); removed.append(j)
                    if len(groups[g])-len(removed)<5: break
            if removed:
                groups[g][:] = [v for j,v in enumerate(groups[g]) if j not in removed]
        state = getattr(evaluate,'evaluation_state',None)
        completed,budget = state() if state is not None else (0,0)
        if getattr(evaluate,'evaluate_batch',None) is not None and budget-completed>=n:
            # Proposals depend only on their own pre-exploration positions.
            # Speculative draws never advance the real search stream.
            proposal_rng = deepcopy(rng)
            proposals,checkpoints = [],[]
            for proposal in autonomy(proposal_rng):
                proposals.append(proposal)
                checkpoints.append(deepcopy(proposal_rng.bit_generator.state))
            rng.bit_generator.state = checkpoints[0]
            try:
                values = evaluate_rows(np.stack([row for _,_,row in proposals]),evaluate)
            except BaseException:
                # Preserve the attempted-row RNG state for a known committed
                # prefix. An opaque backend failure commits no batch results.
                done = state()[0]-completed
                rng.bit_generator.state = checkpoints[min(done,n-1)]
                raise
            rng.bit_generator.state = proposal_rng.bit_generator.state
            for (g,j,row),value in zip(proposals,values):
                accept(g,j,row,value)
        else:
            # Scalar objectives and a partial final stage retain exact order,
            # including the random draws before a budget-rejected evaluation.
            for g,j,row in autonomy(rng):
                accept(g,j,row,evaluate(row))
        convergence.append(float(best[1]))
    diagnostics['group_sizes'] = [len(g) for g in groups]
