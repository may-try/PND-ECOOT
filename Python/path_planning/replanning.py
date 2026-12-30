"""M2 failure replanning: validated old legs plus bounded cached path search."""
import hashlib
import numpy as np
import objective
from .planning import plan_leg,interpolate_safe

M2_CONTROLS=dict(local_initialization=False,early_stop=True,evaluation_cap=True,evaluation_cache=True)


def _cached_leg(provider,start,end):
    left=np.flatnonzero(np.linalg.norm(provider.node_positions-start,axis=1)<=1e-7)
    right=np.flatnonzero(np.linalg.norm(provider.node_positions-end,axis=1)<=1e-7)
    known=[(provider.best_feasible_length[a,b],int(a),int(b)) for a in left for b in right
           if a!=b and provider.success_count[a,b]>0 and np.isfinite(provider.best_feasible_length[a,b])]
    if not known:return None
    _,a,b=min(known)
    path=provider.edge_path(a,b)
    if len(path)<2 or not np.isfinite(path).all() or not np.allclose(path[[0,-1]],np.vstack((start,end)),atol=1e-7,rtol=0):
        return None
    return path


def _path_rng(seed,uid,start,end):
    digest=hashlib.sha256(np.asarray([start,end],dtype='<f8').tobytes()).digest()
    return np.random.default_rng(np.random.SeedSequence([int(seed),int(uid),*np.frombuffer(digest,dtype='<u4').tolist()]))


class FastLegPlanner:
    def __init__(self,result,terrain,provider,seed):
        self.result,self.terrain,self.provider,self.seed=result,terrain,provider,seed
        self.settings=result['config']['objective']
        self.stats=dict(reuse_candidates=0,reused=0,reuse_rejected=0,solver_calls=0,
                        requested_evaluations=0,actual_evaluations=0,cache_hits=0,
                        early_stops=0,baseline_returns=0)
        self.diagnostics=[]

    def __call__(self,start,end,baseline,references,reference_length,uid,target):
        raw=_cached_leg(self.provider,start,end)
        if raw is not None:
            self.stats['reuse_candidates']+=1
            candidate,_=interpolate_safe(raw,self.terrain,self.settings,self.provider.task_positions)
            terrain_ok=objective.path_metrics(candidate,self.terrain,self.settings,self.provider.task_positions)['feasible']
            separation_ok=all(objective.minimum_segment_distance(candidate,other,self.provider.node_positions[0],
                self.settings['base_exemption_radius'],self.settings.get('compute_backend','cpu'))>=self.settings['safe_distance']-1e-9
                for other in references)
            if terrain_ok and separation_ok:
                fitness,_=objective.leg(candidate,self.terrain,references,self.provider.node_positions[0],
                    self.settings,self.provider.task_positions,reference_length=reference_length)
                self.stats['reused']+=1
                self.diagnostics.append(dict(uav_id=uid,to_node=target,reused=True,evaluations=0))
                return dict(optimizer=None,fitness=fitness,path=raw),candidate
            self.stats['reuse_rejected']+=1
        self.stats['solver_calls']+=1
        leg=plan_leg(start,end,baseline,self.terrain,references,self.provider.node_positions[0],
            self.result['config']['algorithm']['path'],self.result['config']['path_optimizer'],self.settings,
            self.provider.task_positions,_path_rng(self.seed,uid,start,end),reference_length=reference_length,
            experiment_controls=M2_CONTROLS)
        opt=leg.get('optimizer')
        diagnostics={} if opt is None else opt['diagnostics']
        requested=0 if opt is None else opt['evaluations']
        cache=diagnostics.get('evaluation_cache',{})
        self.stats['requested_evaluations']+=requested
        self.stats['actual_evaluations']+=cache.get('actual_evaluations',requested)
        self.stats['cache_hits']+=cache.get('cache_hits',0)
        self.stats['early_stops']+=int(diagnostics.get('stopped_early',False))
        self.stats['baseline_returns']+=int(leg.get('used_baseline',False))
        self.diagnostics.append(dict(uav_id=uid,to_node=target,reused=False,evaluations=requested,cache=cache,
            stopped_early=diagnostics.get('stopped_early',False),cap=diagnostics.get('online_evaluation_cap'),
            baseline_returned=leg.get('used_baseline',False),raw_vertices=len(leg['path'])))
        path,_=interpolate_safe(leg['path'],self.terrain,self.settings,self.provider.task_positions)
        if not objective.path_metrics(path,self.terrain,self.settings,self.provider.task_positions)['feasible']:
            raise RuntimeError(f'No feasible M2 path for UAV {uid} to node {target}')
        return leg,path
