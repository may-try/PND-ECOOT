"""Port of the tested single-leg feasible population and geometric explore.

The preparation checks terrain geometry, not F. All screening F calls are made
through the optimizer's evaluator and charged to its original FE budget.
Inter-UAV separation retains the objective's existing soft-penalty semantics.
"""
from copy import deepcopy
from time import perf_counter
import numpy as np
from objective.metrics import path_metrics
from .planning import decode


class FeasibleSeedUnavailable(RuntimeError):
    pass


class FeasiblePopulationUnavailable(RuntimeError):
    pass


def encode(path,count):
    inc=np.diff(path[:count+1],axis=0)
    return np.column_stack((np.linalg.norm(inc[:,:2],axis=1),
        np.arctan2(inc[:,1],inc[:,0]),inc[:,2])).ravel()


def feasible_seed(context,lo,hi):
    """Same forward shortcut DP as run_single_leg_ablation.feasible_seed."""
    started=perf_counter();k=context['settings']['intermediate_points']
    settings=dict(context['settings'],compute_backend='cpu')
    baseline=np.asarray(context['baseline'],dtype=float)
    points=np.asarray(context['points'],dtype=float)
    if (isinstance(k,(bool,np.bool_)) or not isinstance(k,(int,np.integer)) or k<1
        or baseline.ndim!=2 or baseline.shape[1]!=3 or len(baseline)<2
        or points.shape!=(2,3) or not np.isfinite(baseline).all()
        or not np.isfinite(points).all() or lo.shape!=(3*k,) or hi.shape!=lo.shape
        or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(hi<=lo)):
        raise ValueError('Invalid feasible path preparation context')
    np.testing.assert_array_equal(baseline[[0,-1]],points)
    max_dz=settings['maximum_vertical_step'];dense=[baseline[0]];checks=0
    for a,b in zip(baseline[:-1],baseline[1:]):
        pieces=max(1,int(np.ceil(abs(b[2]-a[2])/(max_dz/2))))
        dense.extend(a+(b-a)*t for t in np.arange(1,pieces+1)/pieces)
    def solve(vertices):
        nonlocal checks
        edge={};states={0:(0.,[])}
        for step in range(1,k+2):
            nxt={}
            for i,(cost,route) in states.items():
                for j in range(i+1,len(vertices)):
                    if j!=len(vertices)-1 and (abs(vertices[j,2]-vertices[i,2])>max_dz+1e-10 or
                        np.linalg.norm(vertices[j,:2]-vertices[i,:2])>hi[0]):continue
                    if (i,j) not in edge:
                        checks+=1
                        edge[i,j]=path_metrics(vertices[[i,j]],context['terrain'],settings,context['tasks'])['feasible']
                    if not edge[i,j]:continue
                    value=cost+np.linalg.norm(vertices[j]-vertices[i])
                    if j not in nxt or value<nxt[j][0]:nxt[j]=(value,route+[j])
            if len(vertices)-1 in nxt:return nxt[len(vertices)-1]
            states=nxt
        return None
    vertices=np.asarray(dense);found=solve(vertices);xy_refined=False
    if found is None:
        # Short fleet legs may have a radius smaller than coarse grid spacing.
        # Add points ON the same baseline, never change the objective or K.
        refined=[baseline[0]]
        for a,b in zip(baseline[:-1],baseline[1:]):
            pieces=max(1,int(np.ceil(abs(b[2]-a[2])/(max_dz/2))),
                int(np.ceil(np.linalg.norm(b[:2]-a[:2])/(hi[0]/2))))
            refined.extend(a+(b-a)*t for t in np.arange(1,pieces+1)/pieces)
        vertices=np.asarray(refined);found=solve(vertices);xy_refined=True
    if found is None:
        raise FeasibleSeedUnavailable('No terrain-feasible bounded seed on this coarse-route graph')
    path=vertices[[0]+found[1]]
    while len(path)<k+2:path=np.insert(path,1,path[0],axis=0)
    genes=encode(path,k)
    if np.any(genes<lo-1e-10) or np.any(genes>hi+1e-10):
        raise FeasibleSeedUnavailable('Prepared feasible seed exceeds gene bounds')
    actual=decode(genes,*points,k)
    if not path_metrics(actual,context['terrain'],settings,context['tasks'])['feasible']:
        raise FeasibleSeedUnavailable('Prepared decoded seed failed terrain feasibility')
    return genes,dict(segment_geometry_checks=checks,full_path_geometry_checks=1,
        objective_evaluations=0,seconds=perf_counter()-started,bounded_xy_refinement=xy_refined,
        scope='Geometry-only preparation, separately counted; not objective FE')


class FeasiblePopulation:
    """Tested local perturbation scales, 3000-attempt cap, isolated RNG."""
    def __init__(self,context,common,lo,hi,rng,feasibility,attempt_limit=3000):
        if isinstance(attempt_limit,bool) or not isinstance(attempt_limit,int) or attempt_limit<1:
            raise ValueError('Invalid feasible population attempt limit')
        if not callable(feasibility):raise ValueError('Evaluated feasibility callback required')
        self.context=context;self.common=common.copy();self.lo=lo.copy();self.hi=hi.copy()
        source=deepcopy(rng);entropy=source.integers(0,2**32,size=4,dtype=np.uint32)
        self.rng=np.random.default_rng(np.random.SeedSequence([*map(int,entropy),7319]))
        self.feasibility=feasibility;self.limit=attempt_limit
        self.info=dict(mode='population',state='not_started',screening_evaluations=0,
            screening_rejected=0,generation_attempts=0,bound_rejected=0,
            feasible_count=0,unique_count=0,attempt_limit=attempt_limit,compact_proposals=0,
            rng_policy='private_snapshot_seedsequence_7319',
            geometry='Tested feasible local Cartesian perturbations; no claim of isolated feasibility effect')

    def __call__(self,original,evaluate):
        n,dim=original.shape;k=dim//3;before=evaluate.evaluation_state()[0]
        seed_path=decode(self.common,*self.context['points'],k)
        positions=[];values=[];known=set();self.info['state']='screening'
        def check(candidate):
            value=evaluate(candidate)
            self.info['screening_evaluations']+=1
            flag=np.asarray(self.feasibility(candidate[None]))
            if flag.dtype.kind!='b' or flag.shape!=(1,):
                raise ValueError('Expected evaluated boolean feasibility per row')
            return value,bool(flag[0])
        try:
            local=bool(self.context.get('experiment_controls',{}).get('local_initialization',False))
            self.info['local_initialization']=local
            warm=self.context.get('warm_start_position') if local else None
            warm_good=False
            if warm is not None and np.all(warm>=self.lo) and np.all(warm<=self.hi):
                value,warm_good=check(warm)
                self.info['warm_seed_evaluated']=True
                self.info['warm_seed_accepted']=warm_good
            if warm_good:
                self.common=warm.copy()
                seed_path=decode(self.common,*self.context['points'],k)
                good=True
            else:
                value,good=check(self.common)
            if not good:raise FeasiblePopulationUnavailable('Geometry seed failed actual objective feasibility')
            positions.append(self.common.copy());values.append(value);known.add(self.common.tobytes())
            self.info.update(feasible_count=1,unique_count=1)
            while len(positions)<n and self.info['generation_attempts']<self.limit:
                self.info['generation_attempts']+=1
                path=seed_path.copy()
                if self.info['generation_attempts']<=300:
                    scale=self.rng.uniform(.1,1.) if local else self.rng.uniform(.25,3.)
                    path[1:-1,:2]+=self.rng.normal(size=(k,2))*scale
                    path[1:-1,2]+=self.rng.normal(size=k)*(.1 if local else .2)
                else:
                    # Full-path noise is poorly supported at tight clearance or
                    # saturated vertical bounds. Perturb one axis of one node;
                    # each result still requires a real feasible evaluation.
                    self.info['compact_proposals']+=1
                    index=int(self.rng.integers(1,k+1));axis=int(self.rng.integers(3))
                    path[index,axis]+=self.rng.normal()*min(.05,.025*self.context['terrain']['grid_resolution'])
                candidate=encode(path,k)
                if np.any(candidate<self.lo) or np.any(candidate>self.hi) or candidate.tobytes() in known:
                    self.info['bound_rejected']+=1;continue
                value,good=check(candidate)
                if good:
                    positions.append(candidate);values.append(value);known.add(candidate.tobytes())
                    self.info.update(feasible_count=len(positions),unique_count=len(known))
                else:self.info['screening_rejected']+=1
            if len(positions)!=n:
                raise FeasiblePopulationUnavailable('Full feasible population attempt limit exhausted')
            positions=np.asarray(positions);values=np.asarray(values)
            self.info.update(state='complete',constraint_violation=np.zeros(n),fitness=values,
                normalized_gene_sd=float(np.mean(np.std((positions-self.lo)/(self.hi-self.lo),axis=0))))
            return positions,values,self.info.copy()
        except BaseException:
            self.info['state']='incomplete'
            raise
        finally:
            assert evaluate.evaluation_state()[0]-before==self.info['screening_evaluations']


class GeometryExplore:
    """Tested index2 proposal: one Cartesian internal node, no evaluation."""
    def __init__(self,context,lo,hi):
        self.points=np.asarray(context['points']).copy();self.k=context['settings']['intermediate_points']
        self.lo=lo.copy();self.hi=hi.copy();self.generated=0;self.bound_fallbacks=0
        if not isinstance(self.k,int) or self.k<1 or self.points.shape!=(2,3) or not np.isfinite(self.points).all() or self.lo.shape!=(3*self.k,) or self.hi.shape!=self.lo.shape or not np.isfinite(self.lo).all() or not np.isfinite(self.hi).all() or np.any(self.hi<=self.lo):
            raise ValueError('Invalid geometric explore configuration')
    def __call__(self,elite,progress,rng):
        if not np.isfinite(progress) or not 0<=progress<=1:raise ValueError('Invalid explore progress')
        path=decode(elite,*self.points,self.k)
        index=int(rng.integers(1,self.k+1));sigma=.25+1.75*(1-progress)
        path[index]+=rng.normal(size=3)*np.array([sigma,sigma,.1*sigma])
        proposal=encode(path,self.k);self.generated+=1
        if np.any(proposal<self.lo) or np.any(proposal>self.hi):
            self.bound_fallbacks+=1;return elite.copy()
        return proposal
