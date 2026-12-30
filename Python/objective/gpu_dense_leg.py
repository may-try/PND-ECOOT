"""Isolated ragged dense-path GPU scoring, preserving the old F_leg formula.

Paths are padded into power-of-two buckets. Padding is excluded from continuous
grid checks; all genuine input vertices, including duplicate ones, are retained.
No inter-UAV references are used in this single-leg experiment.
"""
from copy import deepcopy
from functools import lru_cache
import numpy as np
from .gpu_geometry import cupy_module
from .gpu_leg import GpuLegEvaluator, _resident_terrain, _SOURCE as _ORIGINAL_SOURCE
from .metrics import _path
from terrain import sample_height

@lru_cache(maxsize=128)
def _dense_kernel(name, device, width, compact_grid):
    cp=cupy_module()
    source=_ORIGINAL_SOURCE.replace('#define KMAX 256', '#define KMAX '+str(width))
    signature='void grid_leg_cost(const double* paths,const double* cuts,'
    assert source.count(signature)==1
    source=source.replace(signature,'void grid_leg_cost(const int* actual_sizes,const double* paths,const double* cuts,')
    guard='double left=cuts[segment*E+col],right=cuts[segment*E+col+1];values[idx]=0;masks[idx]=0;'
    assert source.count(guard)==1
    source=source.replace(guard,guard+'\n    if(i>=actual_sizes[row]-1)return;')
    if compact_grid:
        start=source.index('extern "C" __global__ void build_grid_cuts(')
        end=source.index('extern "C" __global__ void grid_leg_cost(',start)
        source=source[:start]+r"""
extern "C" __global__ void build_grid_cuts(const double* paths,int P,int K,
 const double* xedges,int ne_x,const double* yedges,int ne_y,double* cuts) {
    const int E=6;long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=(long long)P*(K-1)*E)return;
    long long segment=idx/E;int col=idx%E,row=segment/(K-1),i=segment%(K-1);
    const double* path=paths+(long long)row*K*3;V a=read(path,i),d=sub(read(path,i+1),a);
    double t=INFINITY;
    if(col<2)t=col;
    else if(col<4 && fabs(d.x)>1e-12) {
        int j=(int)floor((a.x-xedges[0])/(xedges[1]-xedges[0]))+col-2;
        if(j>=0&&j<ne_x)t=(xedges[j]-a.x)/d.x;
    } else if(col>=4 && fabs(d.y)>1e-12) {
        int j=(int)floor((a.y-yedges[0])/(yedges[1]-yedges[0]))+col-4;
        if(j>=0&&j<ne_y)t=(yedges[j]-a.y)/d.y;
    }
    cuts[idx]=(t>=0&&t<=1)?t:INFINITY;
}

""" +source[end:]
    with cp.cuda.Device(device):return cp.RawKernel(source,name,options=('--std=c++11','--fmad=false'))

class _DenseBucket(GpuLegEvaluator):
    def __init__(self, terrain_map, reference_paths, base_position, settings,
                 task_positions, path_point_count, maximum_length, population_size, *, reference_length, compact_grid=False):
        if not np.isfinite(maximum_length) or maximum_length<=0 or population_size<1:
            raise ValueError('maximum_length must be finite positive and population_size positive.')
        if not 2 <= path_point_count <= 8192:
            raise ValueError('Resident GPU leg evaluation requires 2..8192 path points.')
        from .functions import _length_reference
        self.reference_length = _length_reference(reference_length)
        self.cp = cp = cupy_module()
        self.settings = deepcopy(settings)
        self.K = path_point_count
        self.A = 3*(self.K-1)
        self.W = 1 << max(1, int(np.ceil(maximum_length/settings['collision_sample_step']) + self.K + 2)-1).bit_length()
        # Bounded scratch arrays, including long reference-path pair tiles.
        self.capacity = max(1, min(population_size, 64, 8_388_608//self.W))
        self.terrain = t = _resident_terrain(terrain_map)
        self.compact_grid=bool(compact_grid)
        self.E = 6 if compact_grid else len(terrain_map['x_edges'])+len(terrain_map['y_edges'])+2
        if (self.K-1)*self.E>8_388_608:
            raise ValueError('GPU grid scratch too large for this leg; use scalar geometry backend.')
        self.capacity = min(self.capacity,max(1,8_388_608//((self.K-1)*self.E)))
        tasks = np.empty((0, 3)) if task_positions is None else _path(task_positions)
        heights, inside = sample_height(terrain_map, tasks[:, :2])
        task_info = np.column_stack((tasks, np.maximum(tasks[:, 2], heights+settings['desired_clearance']), inside))
        self.tasks = cp.asarray(task_info, dtype=cp.float64, order='C')
        self.nt = np.int32(len(tasks))
        self.base = cp.asarray(base_position, dtype=cp.float64)
        self.references = []
        for path in reference_paths:
            start, end = _outside_segments(_path(path), np.asarray(base_position), settings['base_exemption_radius'])
            self.references.append((cp.asarray(start), cp.asarray(end)))
        p, k, w, e = self.capacity, self.K, self.W, self.E
        self.paths = cp.empty((p, k, 3), dtype=cp.float64)
        self.compact = cp.empty_like(self.paths)
        self.arcs = cp.empty((p, k), dtype=cp.float64)
        self.counts = cp.empty(p, dtype=cp.int32)
        self.meta = cp.empty((p, 4), dtype=cp.float64)
        self.approaches = cp.empty((p, k-1), dtype=cp.uint8)
        self.a0 = cp.empty((p, self.A, 3), dtype=cp.float64)
        self.a1 = cp.empty_like(self.a0)
        self.clip_counts = cp.empty(p, dtype=cp.int32)
        self.queries = cp.empty((p, w), dtype=cp.float64)
        self.values = cp.empty((p, w, 5), dtype=cp.float64)
        self.masks = cp.empty((p, w), dtype=cp.uint8)
        self.cuts = cp.empty((p*(k-1), e), dtype=cp.float64)
        self.grid_cost = cp.empty((p, k-1, e-1), dtype=cp.float64)
        self.grid_masks = cp.empty((p, k-1, e-1), dtype=cp.uint8)
        self.minima = cp.empty((p, len(self.references)), dtype=cp.float64)
        self.scores = cp.empty(p, dtype=cp.float64)
        self.components = cp.empty((p, 8), dtype=cp.float64)
        self.device = cp.cuda.runtime.getDevice()
        self._graphs = {}
        self._capture_stream = cp.cuda.Stream(non_blocking=True)
        if self.references:raise ValueError('Dense single-leg evaluator does not accept reference paths')
        self.actual_sizes=cp.empty(self.capacity,dtype=cp.int32)

    def _launch(self,name,size,arguments):
        if name=='grid_leg_cost':arguments=(self.actual_sizes,*arguments)
        _dense_kernel(name,self.device,self.K,self.compact_grid)(((size+255)//256,),(256,),arguments)

    def ragged(self,paths):
        values=[];metrics=[]
        for first in range(0,len(paths),self.capacity):
            part=paths[first:first+self.capacity];p=len(part)
            packed=np.empty((p,self.K,3),dtype=float)
            sizes=np.array([len(path) for path in part],dtype=np.int32)
            for i,path in enumerate(part):packed[i,:len(path)]=path;packed[i,len(path):]=path[-1]
            self.actual_sizes[:p].set(sizes)
            a,b=self._evaluate(packed,include_metrics=True);values.append(a);metrics.append(b)
        return np.concatenate(values),np.vstack(metrics)

class DenseLegEvaluator:
    def __init__(self,terrain,base,settings,tasks,maximum_length,population_size,reference_length):
        if not np.isfinite(maximum_length) or maximum_length<=0:raise ValueError('Invalid maximum length')
        self.args=(terrain,[],base,settings,tasks)
        self.maximum_length=maximum_length;self.population=population_size;self.reference=reference_length
        self.resolution=terrain['grid_resolution']
        self.buckets={}

    def fitness_paths(self,paths,include_metrics=False):
        if isinstance(paths,np.ndarray) and paths.ndim!=3:raise ValueError('Expected a batch of paths')
        paths=list(paths)
        if not paths:return (np.empty(0),np.empty((0,8))) if include_metrics else np.empty(0)
        validated=[]
        for path in paths:
            a=np.asarray(path)
            if a.dtype.kind not in 'iuf' or a.ndim!=2 or a.shape[1]!=3 or not 2<=len(a)<=8192 or not np.isfinite(a).all():
                raise ValueError('Dense paths must be finite real(K,3),2<=K<=8192')
            validated.append(a.astype(float,copy=False))
        groups={}
        for i,path in enumerate(validated):
            width=1<<(len(path)-1).bit_length()
            short=bool(np.max(np.linalg.norm(np.diff(path,axis=0),axis=1)) < self.resolution/2)
            groups.setdefault((width,short),[]).append(i)
        values=np.empty(len(paths));metrics=np.empty((len(paths),8))
        for (width,short),indices in groups.items():
            key=(width,short)
            if key not in self.buckets:
                self.buckets[key]=_DenseBucket(*self.args,width,self.maximum_length,self.population,reference_length=self.reference,compact_grid=short)
            a,b=self.buckets[key].ragged([validated[i] for i in indices]);values[indices]=a;metrics[indices]=b
        return (values,metrics) if include_metrics else values
