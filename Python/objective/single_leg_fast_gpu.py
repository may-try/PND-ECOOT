"""Original FP64 CUDA kernels, merged pinned output and one fence per batch."""
import numpy as np
from objective.gpu_dense_leg import DenseLegEvaluator,_DenseBucket
from objective.gpu_geometry import _session


class _FastBucket(_DenseBucket):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.output=self.cp.empty(self.capacity*9,dtype=self.cp.float64)
        self.scores=self.output[:self.capacity]
        self.components=self.output[self.capacity:].reshape(self.capacity,8)

    def enqueue(self,part):
        cp=self.cp;p=len(part);state=_session.get()
        packed=np.empty((p,self.K,3),dtype=float)
        sizes=np.array([len(path) for path in part],dtype=np.int32)
        for i,path in enumerate(part):packed[i,:len(path)]=path;packed[i,len(path):]=path[-1]
        self.actual_sizes[:p].set(sizes);self.paths[:p].set(packed)
        if p not in self._graphs:
            try:self._graphs[p]=self._capture_graph(p)
            except (cp.cuda.runtime.CUDARuntimeError,cp.cuda.memory.OutOfMemoryError) as error:
                if not isinstance(error,cp.cuda.memory.OutOfMemoryError) and not 900<=error.status<=908:raise
                self._graphs[p]=None
                if state is not None:state['cuda_graph_fallbacks']=state.get('cuda_graph_fallbacks',0)+1
            else:
                if state is not None:state['cuda_graph_captures']=state.get('cuda_graph_captures',0)+1
        captured=self._graphs[p]
        if captured is None:self._execute(p)
        else:
            captured[0].launch()
            if state is not None:state['cuda_graph_launches']=state.get('cuda_graph_launches',0)+1
        count=self.capacity+8*p
        owner=cp.cuda.alloc_pinned_memory(count*8)
        host=np.frombuffer(owner,dtype=np.float64,count=count)
        self.output[:count].get(out=host,blocking=False)
        if state is not None:
            key='batch_fitness_calls' if p>1 else 'single_fitness_calls'
            state[key]=state.get(key,0)+1
            state['resident_fitness_candidates']=state.get('resident_fitness_candidates',0)+p
            state['maximum_fitness_batch']=max(state.get('maximum_fitness_batch',0),p)
        # Keep host owners and pageable upload sources alive until the batch fence.
        return host,owner,packed,sizes,p,self.capacity


class FastDenseLegEvaluator(DenseLegEvaluator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.output_transfers=0;self.batch_fences=0
    def prepare(self,path):
        a=np.asarray(path)
        if a.dtype.kind not in 'iuf' or a.ndim!=2 or a.shape[1]!=3 or not 2<=len(a)<=8192 or not np.isfinite(a).all():raise ValueError('Invalid dense path')
        a=a.astype(float,copy=False)
        return a,1<<(len(a)-1).bit_length(),bool(np.max(np.linalg.norm(np.diff(a,axis=0),axis=1))<self.resolution/2)
    def fitness_paths(self,paths,include_metrics=False):
        if isinstance(paths,np.ndarray) and paths.ndim!=3:raise ValueError('Expected batch of paths')
        return self.fitness_prepared([self.prepare(path) for path in paths],include_metrics)
    def fitness_prepared(self,prepared,include_metrics=False):
        if not prepared:return (np.empty(0),np.empty((0,8))) if include_metrics else np.empty(0)
        groups={};handles=[]
        for i,(_,width,short) in enumerate(prepared):groups.setdefault((width,short),[]).append(i)
        # No arithmetic changes: same bucket widths, order, chunks, kernels and graphs.
        try:
            for (width,short),indices in groups.items():
                key=(width,short)
                if key not in self.buckets:self.buckets[key]=_FastBucket(*self.args,width,self.maximum_length,self.population,reference_length=self.reference,compact_grid=short)
                bucket=self.buckets[key]
                for first in range(0,len(indices),bucket.capacity):
                    ids=indices[first:first+bucket.capacity]
                    handles.append((ids,bucket.enqueue([prepared[i][0] for i in ids])))
                    self.output_transfers+=1
        finally:
            if self.buckets:
                next(iter(self.buckets.values())).cp.cuda.get_current_stream().synchronize()
                self.batch_fences+=1
        values=np.empty(len(prepared));metrics=np.empty((len(prepared),8))
        for ids,(host,owner,packed,sizes,p,capacity) in handles:
            result=host[:p]
            if not np.isfinite(result).all():raise ValueError('Nonfinite GPU fitness or maximum_length sampling capacity exceeded.')
            values[ids]=result;metrics[ids]=host[capacity:capacity+8*p].reshape(p,8)
        return (values,metrics) if include_metrics else values
