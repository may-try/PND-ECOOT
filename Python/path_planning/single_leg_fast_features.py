"""Same node features for a fixed single leg; bounded static-geometry cache."""
from collections import OrderedDict
import numpy as np
from terrain import sample_height,actual_surface_height
from path_planning.planning import decode


def make_fast_node_features(case):
    start,end=np.asarray(case['points'],dtype=float).copy()
    settings=dict(case['settings']);terrain=case['terrain'];count=settings['intermediate_points']
    if isinstance(count,bool) or not isinstance(count,(int,np.integer)) or count<1:
        raise ValueError('count must be a positive integer')
    if start.shape!=(3,) or end.shape!=(3,) or not np.isfinite([start,end]).all():
        raise ValueError('Invalid endpoints')
    dimension=3*count;scale=max(float(np.linalg.norm(end-start)),float(terrain['grid_resolution']))
    reference_length=float(case['reference_length'])
    if not np.isfinite(reference_length) or reference_length<=0 or not np.isfinite(scale) or scale<=0:
        raise ValueError('Invalid feature scale')
    tasks=case['tasks']
    tasks=np.empty((0,3)) if tasks is None else np.asarray(tasks,dtype=float).copy()
    if tasks.ndim!=2 or tasks.shape[1]!=3 or not np.isfinite(tasks).all():raise ValueError('Invalid tasks')
    heights,inside=sample_height(terrain,tasks[:,:2])
    terminal_upper=np.maximum(tasks[:,2],heights+settings['desired_clearance'])
    geometry_cache=OrderedDict();coordinate_cache=OrderedDict()
    stats=dict(scene_terrain_samples=0,scene_distance_queries=0,scene_gpu_height_calls=0,
        scene_cpu_height_calls=0,scene_gpu_distance_calls=0,scene_cpu_distance_calls=0,
        geometry_cache_hits=0,geometry_cache_misses=0,terminal_metadata_queries=int(bool(len(tasks))))

    def coordinates(genes):
        key=np.asarray(genes,dtype=float).tobytes()
        if key not in coordinate_cache:
            coordinate_cache[key]=((decode(genes,start,end,count)[1:-1]-start)/scale).ravel()
            if len(coordinate_cache)>256:coordinate_cache.popitem(last=False)
        else:coordinate_cache.move_to_end(key)
        return coordinate_cache[key]

    def geometry(rows):
        paths=np.stack([decode(row,start,end,count) for row in rows])
        if not np.isfinite(paths).all():raise ValueError('Decoded scene paths must be finite')
        samples=np.concatenate((paths[:,1:-1],.5*(paths[:,:-1]+paths[:,1:])),axis=1)
        flat=samples.reshape(-1,3)
        heights,valid_inside=sample_height(terrain,flat[:,:2],compute_backend=settings.get('compute_backend','cpu'))
        stats['scene_terrain_samples']+=len(flat);stats['scene_cpu_height_calls']+=1
        clearance=flat[:,2]-heights;valid=valid_inside&np.isfinite(clearance)
        checked=clearance.copy();required=np.full(len(flat),settings['minimum_clearance'])
        terminal=np.zeros(len(flat),dtype=bool)
        if len(tasks):
            same_xy=np.max(np.abs(flat[:,None,:2]-tasks[None,:,:2]),axis=2)<=1e-8
            terminal=np.any(same_xy&inside[None,:]&(flat[:,None,2]>=tasks[None,:,2]-1e-9)&
                (flat[:,None,2]<=terminal_upper[None,:]+1e-9),axis=1)
        if terminal.any():
            surface,surface_inside=actual_surface_height(terrain,flat[terminal,:2])
            stats['scene_terrain_samples']+=int(terminal.sum());stats['scene_cpu_height_calls']+=1
            checked[terminal]=flat[terminal,2]-surface;required[terminal]=0.
            valid[terminal]&=surface_inside&np.isfinite(surface)
        margin=(checked-required)/max(settings['desired_clearance']-settings['minimum_clearance'],1.)
        margin=np.where(valid,np.clip(margin,-1.,1.),-1.).reshape(len(rows),-1)
        low=(valid&(checked<required-1e-9)).reshape(len(rows),-1)
        high=(valid&(clearance>settings['maximum_clearance']+1e-9)).reshape(len(rows),-1)
        invalid=(~valid).reshape(len(rows),-1)
        vectors=np.diff(paths,axis=1);lengths=np.linalg.norm(vectors,axis=2);moving=lengths>1e-12
        climbs=np.abs(np.arctan2(vectors[:,:,2],np.linalg.norm(vectors[:,:,:2],axis=2)))
        climbs=np.where(moving,climbs/settings['climb_reference_angle'],0.)
        turning=moving[:,:-1]&moving[:,1:]
        cosine=np.sum(vectors[:,:-1]*vectors[:,1:],axis=2)/np.maximum(lengths[:,:-1]*lengths[:,1:],1e-24)
        turns=np.where(turning,np.arccos(np.clip(cosine,-1.,1.))/settings['turn_reference_angle'],0.)
        summaries=np.column_stack((margin.min(axis=1),np.quantile(margin,.1,axis=1),low.mean(axis=1),
            high.mean(axis=1),invalid.mean(axis=1),np.zeros(len(rows)),np.ones(len(rows)),
            np.clip(lengths.sum(axis=1)/reference_length,0.,8.),
            np.clip(turns.sum(axis=1)/np.maximum(turning.sum(axis=1),1),0.,4.),
            np.clip(turns.max(axis=1),0.,4.),np.clip(climbs.sum(axis=1)/np.maximum(moving.sum(axis=1),1),0.,4.),
            np.clip(climbs.max(axis=1),0.,4.)))
        ordered=((paths[:,1:-1]-start)/scale).reshape(len(rows),dimension)
        return [(summaries[i].copy(),ordered[i].copy(),margin[i].copy(),valid.reshape(len(rows),-1)[i].astype(float)) for i in range(len(rows))]

    width=2*dimension+4+12+dimension+2*(2*count+1)+1
    def features(candidates,reference,*,best,lower_bound,span,progress,comparison_fitness):
        rows,ref,optimum=np.asarray(candidates),np.asarray(reference),np.asarray(best)
        if rows.dtype.kind not in 'iuf' or rows.ndim!=2 or rows.shape[1]!=dimension or not np.isfinite(rows).all() or any(p.dtype.kind not in 'iuf' or p.shape!=(dimension,) or not np.isfinite(p).all() for p in (ref,optimum)):
            raise ValueError('Node features require finite real candidate/reference/best genes')
        score=np.asarray(comparison_fitness)
        if score.ndim!=0 or score.dtype.kind not in 'iuf' or not np.isfinite(score):raise ValueError('Expected known finite scalar fitness')
        if not np.isfinite(progress) or not 0<=progress<=1:raise ValueError('Invalid progress')
        if not len(rows):return np.empty((0,width))
        keys=[np.asarray(row,dtype=float).tobytes() for row in rows]
        # Do not evict entries until the complete output owns their data.
        missing=list(dict.fromkeys(k for k in keys if k not in geometry_cache))
        indices={key:i for i,key in enumerate(keys)}
        if missing:
            for key,item in zip(missing,geometry(rows[[indices[key] for key in missing]])):geometry_cache[key]=item
        stats['geometry_cache_misses']+=len(missing);stats['geometry_cache_hits']+=len(rows)-len(missing)
        parts=[geometry_cache[key] for key in keys]
        summaries,ordered,margin,valid=(np.stack([p[j] for p in parts]) for j in range(4))
        current,global_best=coordinates(ref),coordinates(optimum)
        if not np.isfinite(ordered).all() or not np.isfinite(current).all() or not np.isfinite(global_best).all():
            raise ValueError('Decoded node coordinates must be finite')
        delta,delta_best=ordered-current,ordered-global_best;guide=global_best-current
        steps,distances=np.linalg.norm(delta,axis=1),np.linalg.norm(delta_best,axis=1)
        alignment=np.sum(delta*guide,axis=1)/np.maximum(steps*np.linalg.norm(guide),1e-12)
        generic=np.column_stack((delta,delta_best,np.full(len(rows),progress),steps/np.sqrt(dimension),distances/np.sqrt(dimension),alignment))
        value=float(score);context=np.sign(value)*np.log1p(abs(value))/(1+np.log1p(abs(value)))
        result=np.column_stack((generic,summaries,ordered,margin,valid,np.full(len(rows),context)))
        for key in keys:geometry_cache.move_to_end(key)
        while len(geometry_cache)>512:geometry_cache.popitem(last=False)
        return result
    features.width=width;features.complete_pair_features=True;features.is_zero=False;features.stats=stats
    return features
