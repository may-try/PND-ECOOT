"""Path planning with feasible initialization and geometric exploration."""
from .internal.path_core import optimize_path
from time import perf_counter
import numpy as np


class _SeedFound(Exception):
    pass


class _RepairLimit(Exception):
    pass


def _repair_seed(population_size,iterations,lo,hi,evaluate,initial_position,rng):
    """Existing network-off search, stopping at an actually feasible candidate.

    Used only when the coarse-route graph has no bounded seed. Every evaluation
    is made through the SAME outer budget evaluator, never an offline objective.
    """
    before,budget=evaluate.evaluation_state();limit=min(3000,budget-before)
    chosen=None;fitness=None;stats={};started=perf_counter()
    def check(rows,values):
        nonlocal chosen,fitness
        flags=np.asarray(evaluate.evaluated_feasibility(rows))
        if flags.dtype.kind!='b' or flags.shape!=(len(rows),):raise ValueError('Invalid seed repair feasibility')
        good=np.flatnonzero(flags)
        if len(good):
            i=good[np.argmin(values[good])];chosen=rows[i].copy();fitness=float(values[i]);raise _SeedFound
        if evaluate.evaluation_state()[0]-before>=limit:raise _RepairLimit
    def scalar(x):
        if evaluate.evaluation_state()[0]-before>=limit:raise _RepairLimit
        value=evaluate(x);check(x[None],np.array([value]));return value
    scalar.evaluation_state=evaluate.evaluation_state
    scalar.evaluated_feasibility=evaluate.evaluated_feasibility
    if callable(getattr(evaluate,'evaluate_batch',None)):
        def batch(rows):
            remaining=int(limit-(evaluate.evaluation_state()[0]-before))
            if remaining<=0:raise _RepairLimit
            selected=rows[:remaining];values=evaluate.evaluate_batch(selected)
            check(selected,values)
            if len(selected)<len(rows):raise _RepairLimit
            return values
        scalar.evaluate_batch=batch
    try:
        # The repair needs feasible geometry, so its networks stay off. Omit
        # scene inputs unused by its random selection; main search retains149.
        optimize_path(population_size,iterations,lo,hi,scalar,initial_position,
            rng,[],stats,network_enabled=False,weighted_training=False,utility_gate=False)
    except (_SeedFound,_RepairLimit):pass
    return chosen,dict(evaluations=evaluate.evaluation_state()[0]-before,
        found=chosen is not None,fitness=fitness,limit=limit,seconds=perf_counter()-started,
        policy='existing_search_network_off; same_online_FE_budget')


def PairNet_dual_value_gate_explore(population_size,iterations,lower_bound,upper_bound,
        evaluate,initial_position,rng,convergence,diagnostics, *, weighted_training=True,utility_gate=True):
    from path_planning.feasible_search import (
        feasible_seed,FeasiblePopulation,GeometryExplore,FeasiblePopulationUnavailable,
        FeasibleSeedUnavailable)
    for flag in (weighted_training,utility_gate):
        if not isinstance(flag,(bool,np.bool_)):raise ValueError('Value-gate switches must be boolean')
    context=getattr(evaluate,'path_search_context',None)
    if context is None:raise ValueError('PairNet_dual_value_gate_explore requires a path planning context')
    feasibility=getattr(evaluate,'evaluated_feasibility',None)
    started=perf_counter();repair=None
    try:
        common,preparation=feasible_seed(context,lower_bound,upper_bound)
    except FeasibleSeedUnavailable as error:
        preparation=dict(state='coarse_graph_unavailable',error=str(error),
            seconds=perf_counter()-started,objective_evaluations=0)
        common,repair=_repair_seed(population_size,iterations,lower_bound,upper_bound,
            evaluate,initial_position,rng)
        if common is None:
            diagnostics.update(mode='pairnet_dual_value_gate_explore',
                feasible_seed_preparation=preparation,seed_repair=repair,
                initialization_attempt=dict(state='seed_repair_failed',feasible_count=0,screening_evaluations=0),
                initialization_failure='No evaluated feasible seed within the repair allowance',
                feasible_population_enabled=True,geometry_explore_enabled=True,geometric_explore_generated=0)
            return
    initializer=FeasiblePopulation(context,common,lower_bound,upper_bound,rng,feasibility)
    explore=GeometryExplore(context,lower_bound,upper_bound)
    try:
        optimize_path(population_size,iterations,lower_bound,upper_bound,
            evaluate,initial_position,rng,convergence,diagnostics,
            initializer=initializer,local_explore=explore,
            weighted_training=weighted_training,utility_gate=utility_gate)
    except FeasiblePopulationUnavailable as error:
        # The optimizer has recorded every completed screening F and its best.
        # Return that evaluated best through the public contract; no fake 30/30.
        diagnostics['initialization_failure']=str(error)
    finally:
        diagnostics['mode']='pairnet_dual_value_gate_explore'
        diagnostics['feasible_seed_preparation']=preparation
        diagnostics['initialization_attempt']=initializer.info.copy()
        if repair is not None:diagnostics['seed_repair']=repair
        diagnostics['feasible_population_enabled']=True
        diagnostics['geometry_explore_enabled']=True
        diagnostics['integration_scope']='path_only; existing terrain-feasibility definition'
