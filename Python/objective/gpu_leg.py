"""Resident FP64 flight-leg objective, scalar and independent-candidate batches.

Input paths: (P,K,3). Output fitness: (P,). Fixed geometry lives on the GPU
for exactly one leg optimization. Candidate generation/RNG stay on the CPU.
"""
from copy import deepcopy
from functools import lru_cache
import numpy as np

from .conflict import _outside_segments
from .gpu_geometry import cupy_module, _session, _DISTANCE_SOURCE
from .metrics import _path
from terrain import sample_height

METRIC_NAMES = ('length', 'threat_cost', 'height_cost', 'smoothness_cost',
                'constraint_violation', 'conflict_cost', 'angle_sum', 'angle_count')

_SOURCE = _DISTANCE_SOURCE + r'''
#define NAN __longlong_as_double(0x7ff8000000000000LL)
#define KMAX 256

__device__ double next_value(const double* v,const unsigned char* mask,
 int* position,int stride,int column,int bit) {
    while(!(mask[*position]&bit)) ++(*position);
    double result=v[(long long)(*position)*stride+column];
    ++(*position); return result;
}
// NumPy's 8-accumulator pairwise summation, in filtered element order.
__device__ double masked_sum(const double* v,const unsigned char* mask,
 int width,int stride,int column,int bit) {
    int count=0; for(int i=0;i<width;++i) count+=(mask[i]&bit)!=0;
    if(!count) return 0.0;
    int rights[32],ready[32],top=0,pos=0,current=count;
    double lefts[32];
    while(true) {
        while(current>128) {
            int half=current/2;half-=half%8;
            rights[top]=current-half;ready[top]=0;++top;current=half;
        }
        double result;
        if(current<8) {
            result=-0.0;
            for(int i=0;i<current;++i) result+=next_value(v,mask,&pos,stride,column,bit);
        } else {
            double r[8];for(int j=0;j<8;++j) r[j]=next_value(v,mask,&pos,stride,column,bit);
            int i=8;
            for(;i<current-current%8;i+=8)
                for(int j=0;j<8;++j) r[j]+=next_value(v,mask,&pos,stride,column,bit);
            result=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]));
            for(;i<current;++i) result+=next_value(v,mask,&pos,stride,column,bit);
        }
        while(top && ready[top-1]) {result=lefts[top-1]+result;--top;}
        if(!top) return result;
        lefts[top-1]=result;ready[top-1]=1;current=rights[top-1];
    }
}

__device__ double grid_height(V p,const double* grid,int nx,int ny,
 double x0,double y0,double step,bool* valid) {
    double u=(p.x-x0)/step,v=(p.y-y0)/step;
    *valid=isfinite(p.x)&&isfinite(p.y)&&u>=0.0&&u<=nx&&v>=0.0&&v<=ny;
    if(!*valid) return NAN;
    int c=(int)fmin(nx-1.0,fmax(0.0,floor(u))),r=(int)fmin(ny-1.0,fmax(0.0,floor(v)));
    bool bx=fabs(u-nearbyint(u))<1e-9&&u<nx,by=fabs(v-nearbyint(v))<1e-9&&v<ny;
    double h=grid[(long long)r*nx+c];
    for(int dx=0;dx<2;++dx) for(int dy=0;dy<2;++dy) {
        int cc=c-dx*bx,rr=r-dy*by;
        if(cc>=0&&rr>=0) {
            double z=grid[(long long)rr*nx+cc];
            h=(isnan(h)||isnan(z))?NAN:fmax(h,z);
        }
    }
    return h;
}

__device__ double actual_height(V p,const double* raw,const double* triangles,
 const long long* offsets,const int* ids,int has_mesh,int nx,int ny,
 double x0,double y0,double step,double ground,bool* valid) {
    if(!has_mesh) return grid_height(p,raw,nx,ny,x0,y0,step,valid);
    double u=(p.x-x0)/step,v=(p.y-y0)/step;
    *valid=isfinite(p.x)&&isfinite(p.y)&&u>=0.0&&u<=nx&&v>=0.0&&v<=ny;
    if(!*valid) return NAN;
    int c=(int)fmin(nx-1.0,fmax(0.0,floor(u))),r=(int)fmin(ny-1.0,fmax(0.0,floor(v)));
    long long cell=(long long)r*nx+c;double h=ground;
    for(long long k=offsets[cell];k<offsets[cell+1];++k) {
        const double* t=triangles+9*ids[k];
        V a=read(t,0),b=read(t,1),c0=read(t,2);
        V ab=sub(b,a),ac=sub(c0,a),ap=sub(p,a);
        double det=ab.x*ac.y-ab.y*ac.x;
        if(fabs(det)>1e-12) {
            double beta=(ap.x*ac.y-ap.y*ac.x)/det;
            double gamma=(ab.x*ap.y-ab.y*ap.x)/det;
            if(beta>=-1e-9&&gamma>=-1e-9&&beta+gamma<=1.0+1e-9)
                h=fmax(h,(a.z+beta*(b.z-a.z))+gamma*(c0.z-a.z));
        } else {
            for(int edge=0;edge<3;++edge) {
                V s=read(t,edge),e=read(t,(edge+1)%3),d=sub(e,s);
                double squared=d.x*d.x+d.y*d.y;
                double px=p.x-s.x,py=p.y-s.y;
                if(squared<=1e-24) {
                    if(sqrt(px*px+py*py)<=1e-9) h=fmax(h,fmax(s.z,e.z));
                } else {
                    double f=(px*d.x+py*d.y)/squared;
                    double dx=p.x-(s.x+f*d.x),dy=p.y-(s.y+f*d.y);
                    if(f>=-1e-9&&f<=1.0+1e-9&&sqrt(dx*dx+dy*dy)<=1e-9)
                        h=fmax(h,s.z+f*(e.z-s.z));
                }
            }
        }
    }
    return h;
}

__device__ bool terminal(V p,const double* tasks,int count) {
    for(int j=0;j<count;++j) {
        const double* t=tasks+5*j;
        if(t[4] && fmax(fabs(p.x-t[0]),fabs(p.y-t[1]))<=1e-8
           &&p.z>=t[2]-1e-9&&p.z<=t[3]+1e-9) return true;
    }
    return false;
}

extern "C" __global__ void prepare_leg(const double* paths,int P,int K,
 const double* tasks,int nt,const double* base,double radius,double climb_ref,double turn_ref,
 double* compact,double* arcs,int* counts,double* meta,unsigned char* approach,
 double* a0,double* a1,int* clip_counts) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=P)return;
    const double* path=paths+(long long)row*K*3;
    double* cp=compact+(long long)row*K*3;double* arc=arcs+(long long)row*K;
    double lengths[KMAX],climbs[KMAX];unsigned char valid[KMAX],climb_mask[KMAX];
    V centre={base[0],base[1],base[2]};int nc=1,clips=0,angle_count=0;
    cp[0]=path[0];cp[1]=path[1];cp[2]=path[2];arc[0]=0;
    for(int i=0;i<K-1;++i) {
        V p=read(path,i),end=read(path,i+1),d=sub(end,p);
        lengths[i]=sqrt(dot(d,d));valid[i]=1;climb_mask[i]=lengths[i]>1e-12;
        double beta=atan2(d.z,sqrt(d.x*d.x+d.y*d.y));
        double normalized=fabs(beta)/climb_ref;climbs[i]=normalized*normalized;
        angle_count+=climb_mask[i]!=0;
        approach[(long long)row*(K-1)+i]=sqrt(d.x*d.x+d.y*d.y)<=1e-8
                                            &&(terminal(p,tasks,nt)||terminal(end,tasks,nt));
        if(lengths[i]>1e-12) {
            V old=read(cp,nc-1),delta=sub(end,old);
            arc[nc]=arc[nc-1]+sqrt(dot(delta,delta));
            cp[3*nc]=end.x;cp[3*nc+1]=end.y;cp[3*nc+2]=end.z;++nc;
        }
        double squared=dot(d,d);if(squared<1e-24)continue;
        double cut[4]={0,1,0,0};int ncut=2;
        V w=sub(p,centre);double ct=-dot(d,w)/squared;
        V perpendicular=add(w,mul(d,ct));double remaining=radius*radius-dot(perpendicular,perpendicular);
        if(radius>0&&remaining>=0) {
            double dt=sqrt(remaining/squared);
            if(ct-dt>0&&ct-dt<1)cut[ncut++]=ct-dt;
            if(ct+dt>0&&ct+dt<1)cut[ncut++]=ct+dt;
        }
        for(int j=1;j<ncut;++j) {double x=cut[j];int k=j;while(k&&cut[k-1]>x){cut[k]=cut[k-1];--k;}cut[k]=x;}
        for(int j=0;j<ncut-1;++j) {
            if(cut[j]==cut[j+1])continue;
            V mid=add(p,mul(d,(cut[j]+cut[j+1])/2));V rel=sub(mid,centre);
            if(radius<=0||sqrt(dot(rel,rel))>=radius-1e-10) {
                V s=add(p,mul(d,cut[j])),e=add(p,mul(d,cut[j+1]));
                long long out=((long long)row*3*(K-1)+clips)*3;
                a0[out]=s.x;a0[out+1]=s.y;a0[out+2]=s.z;
                a1[out]=e.x;a1[out+1]=e.y;a1[out+2]=e.z;++clips;
            }
        }
    }
    double total=masked_sum(climbs,climb_mask,K-1,1,0,1);
    for(int i=1;i<K-1;++i) if(climb_mask[i-1]&&climb_mask[i]) {
        V left=sub(read(path,i),read(path,i-1)),right=sub(read(path,i+1),read(path,i));
        double cosine=dot(left,right)/(lengths[i-1]*lengths[i]);
        double normalized=acos(fmin(1.0,fmax(-1.0,cosine)))/turn_ref;
        total+=normalized*normalized;++angle_count;
    }
    counts[row]=nc;clip_counts[row]=clips;
    meta[4*row]=masked_sum(lengths,valid,K-1,1,0,1);
    meta[4*row+1]=total;meta[4*row+2]=angle_count;meta[4*row+3]=arc[nc-1];
}

extern "C" __global__ void build_queries(const double* arcs,const int* counts,
 int P,int K,int W,double step,double* queries) {
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=(long long)P*W)return;
    int row=idx/W,col=idx%W,n=counts[row];const double* arc=arcs+(long long)row*K;
    double q=INFINITY;
    if(col<W-K) {double t=col*step;if(t<arc[n-1])q=t;}
    else if(col-(W-K)<n) q=arc[col-(W-K)];
    queries[idx]=q;
}

extern "C" __global__ void sample_leg(const double* queries,const double* compact,
 const double* arcs,const int* counts,int P,int K,int W,const double* grid,const double* raw,
 const double* triangles,const long long* offsets,const int* ids,int has_mesh,
 int nx,int ny,double x0,double y0,double resolution,double ground,
 const double* tasks,int nt,double minimum,double desired,double maximum,double height_ref,
 double* values,unsigned char* masks) {
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=(long long)P*W)return;
    int row=idx/W,col=idx%W;double q=queries[idx];double* out=values+5*idx;
    for(int i=0;i<5;++i)out[i]=0;masks[idx]=0;
    if(!isfinite(q))return;
    bool unique=col==0||q!=queries[idx-1];
    const double* path=compact+(long long)row*K*3;const double* arc=arcs+(long long)row*K;
    int n=counts[row],j=0;while(j+1<n&&arc[j+1]<=q)++j;
    V point=read(path,j);
    if(j+1<n&&q!=arc[j]) {
        V b=read(path,j+1);double d=arc[j+1]-arc[j];
        point={point.x+((b.x-point.x)/d)*(q-arc[j]),
               point.y+((b.y-point.y)/d)*(q-arc[j]),point.z+((b.z-point.z)/d)*(q-arc[j])};
    }
    bool inside;double h=grid_height(point,grid,nx,ny,x0,y0,resolution,&inside);
    double clearance=point.z-h;bool finite=inside&&isfinite(clearance);
    if(finite) {
        double phi=fmax(0.0,desired-clearance)/fmax(desired-minimum,1.0);out[0]=phi*phi;
        double z=(clearance-desired)/height_ref;out[1]=z*z;
    }
    double checked=clearance,required=minimum;
    if(terminal(point,tasks,nt)) {
        bool actual_inside;double actual=actual_height(point,raw,triangles,offsets,ids,has_mesh,nx,ny,x0,y0,resolution,ground,&actual_inside);
        checked=point.z-actual;required=0;finite=finite&&actual_inside&&isfinite(actual);
    }
    unsigned char mask=unique?1:0;
    if(unique&&inside&&isfinite(clearance))mask|=2;
    if(unique&&finite)mask|=32;
    if(unique&&finite&&checked<required-1e-9) {double d=(required-checked)/height_ref;out[2]=1+d*d;mask|=4;}
    if(unique&&finite&&clearance>maximum+1e-9) {double d=(clearance-maximum)/height_ref;out[3]=d*d;mask|=8;}
    masks[idx]=mask;
}

extern "C" __global__ void integrate_threat(const double* queries,int P,int W,
 double* values,unsigned char* masks) {
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=(long long)P*W||!(masks[idx]&1))return;
    int col=idx%W,j=col+1;long long begin=idx-col;
    while(j<W&&queries[begin+j]==queries[idx])++j;
    if(j<W&&isfinite(queries[begin+j])) {
        values[5*idx+4]=(queries[begin+j]-queries[idx])*(values[5*idx]+values[5*(begin+j)])/2;
        masks[idx]|=16;
    }
}

extern "C" __global__ void build_grid_cuts(const double* paths,int P,int K,
 const double* xedges,int ne_x,const double* yedges,int ne_y,double* cuts) {
    int E=2+ne_x+ne_y;long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=(long long)P*(K-1)*E)return;
    long long segment=idx/E;int col=idx%E,row=segment/(K-1),i=segment%(K-1);
    const double* p=paths+(long long)row*K*3;V a=read(p,i),d=sub(read(p,i+1),a);
    double t=INFINITY;
    if(col<2)t=col;
    else if(col<2+ne_x &&fabs(d.x)>1e-12)t=(xedges[col-2]-a.x)/d.x;
    else if(col>=2+ne_x&&fabs(d.y)>1e-12)t=(yedges[col-2-ne_x]-a.y)/d.y;
    cuts[idx]=(t>=0&&t<=1)?t:INFINITY;
}

extern "C" __global__ void grid_leg_cost(const double* paths,const double* cuts,
 const unsigned char* approaches,int P,int K,int E,const double* grid,const double* raw,
 const double* triangles,const long long* offsets,const int* ids,int has_mesh,
 int nx,int ny,double x0,double y0,double resolution,double ground,double minimum,double height_ref,
 double* values,unsigned char* masks) {
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=(long long)P*(K-1)*(E-1))return;
    long long segment=idx/(E-1);int col=idx%(E-1),row=segment/(K-1),i=segment%(K-1);
    double left=cuts[segment*E+col],right=cuts[segment*E+col+1];values[idx]=0;masks[idx]=0;
    if(!isfinite(right)||right<=left)return;
    const double* path=paths+(long long)row*K*3;V a=read(path,i),d=sub(read(path,i+1),a);
    V point=add(a,mul(d,(left+right)/2));double minz=fmin(a.z+left*d.z,a.z+right*d.z);
    bool inside;double h,required;
    if(approaches[segment]) {h=actual_height(point,raw,triangles,offsets,ids,has_mesh,nx,ny,x0,y0,resolution,ground,&inside);required=0;}
    else {h=grid_height(point,grid,nx,ny,x0,y0,resolution,&inside);required=minimum;}
    double clearance=minz-h;bool valid=inside&&isfinite(clearance);unsigned char mask=1;
    if(valid)mask|=2;
    if(valid&&clearance<required-1e-9) {double z=(required-clearance)/height_ref;values[idx]=1+z*z;mask|=4;}
    masks[idx]=mask;
}

extern "C" __global__ void batch_segment_squared(const double* a0,const double* a1,
 const int* counts,const double* b0,const double* b1,int P,int A,int B,double* out) {
    long long k=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(k>=(long long)P*A*B)return;
    int row=k/(A*B),i=(k/B)%A,j=k%B;if(i>=counts[row]){out[k]=INFINITY;return;}
    long long ai=(long long)row*A+i;V p=read(a0,ai),q=read(b0,j);
    V u=sub(read(a1,ai),p),v=sub(read(b1,j),q),w=sub(p,q),uv=cross(u,v);
    double den=dot(uv,uv),best=INFINITY;
    if(den>DBL_MIN) {double s=dot(cross(v,w),uv)/den,t=dot(cross(u,w),uv)/den;
        if(s>=0&&s<=1&&t>=0&&t<=1){V r=sub(add(w,mul(u,s)),mul(v,t));best=dot(r,r);}}
    best=fmin(best,endpoint(w,v));best=fmin(best,endpoint(add(w,u),v));
    best=fmin(best,endpoint(mul(w,-1.0),u));best=fmin(best,endpoint(add(mul(w,-1.0),v),u));out[k]=best;
}

extern "C" __global__ void finish_leg(const double* meta,const double* samples,
 const unsigned char* sample_masks,int P,int K,int W,int E,const double* grid_cost,
 const unsigned char* grid_masks,const double* minimum_squared,int references,double safe_distance,
 double sampling_limit,double reference_length,double* scores,double* components) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=P)return;
    const double* v=samples+(long long)row*W*5;const unsigned char* m=sample_masks+(long long)row*W;
    int nh=0,bad=0;for(int i=0;i<W;++i){nh+=(m[i]&2)!=0;bad+=(m[i]&1)&&!(m[i]&32);}
    double length=meta[4*row];double threat=length>0?masked_sum(v,m,W,5,4,16)/length:0;
    double height=nh?masked_sum(v,m,W,5,1,2)/nh:0;
    double smooth=meta[4*row+1]/fmax(meta[4*row+2],1.0);
    double hard=(bad+masked_sum(v,m,W,5,2,4))+masked_sum(v,m,W,5,3,8);
    for(int i=0;i<K-1;++i) {
        long long offset=((long long)row*(K-1)+i)*(E-1);int nbad=0;
        for(int j=0;j<E-1;++j)nbad+=(grid_masks[offset+j]&1)&&!(grid_masks[offset+j]&2);
        hard+=nbad+masked_sum(grid_cost+offset,grid_masks+offset,E-1,1,0,4);
    }
    double conflict=0;
    for(int j=0;j<references;++j) {
        double sq=minimum_squared[(long long)row*references+j];
        double distance=sq<1e-18?0:sqrt(fmax(sq,0.0));double penalty=fmax(0.0,1-distance/safe_distance);
        conflict+=penalty*penalty;
    }
    conflict/=fmax(references,1.0);
    double fitness=(((((.30*length/reference_length+.10*threat)+.15*height)+.20*smooth)+2*conflict)+1e6*hard);
    scores[row]=meta[4*row+3]>sampling_limit?NAN:fitness;
    double* out=components+8*row;out[0]=length;out[1]=threat;out[2]=height;out[3]=smooth;
    out[4]=hard;out[5]=conflict;out[6]=meta[4*row+1];out[7]=meta[4*row+2];
}
'''


@lru_cache(maxsize=32)
def _kernel(name, device):
    cp = cupy_module()
    with cp.cuda.Device(device):
        return cp.RawKernel(_SOURCE, name, options=('--std=c++11', '--fmad=false'))


def _resident_terrain(terrain_map):
    cp = cupy_module()
    state = _session.get()
    cache = state['terrains'] if state is not None else {}
    key = (id(terrain_map), 'leg_objective', cp.cuda.runtime.getDevice())
    if key in cache:
        return cache[key][1]
    ny, nx = terrain_map['elevation'].shape
    mesh = 'mesh_points' in terrain_map and 'mesh_faces' in terrain_map
    triangles = terrain_map.get('_triangles') if mesh else np.empty((0, 3, 3))
    if triangles is None:
        triangles = terrain_map['mesh_points'][terrain_map['mesh_faces']]
    cells = terrain_map.get('_triangle_cells')
    offsets = np.zeros(nx*ny+1, dtype=np.int64)
    ids = []
    for cell in range(nx*ny):
        selected = cells.get(str(cell), []) if cells is not None else range(len(triangles))
        ids.extend(selected)
        offsets[cell+1] = len(ids)
    value = dict(grid=cp.asarray(terrain_map['elevation'], dtype=cp.float64, order='C'),
                 raw=cp.asarray(terrain_map['raw_elevation'], dtype=cp.float64, order='C'),
                 triangles=cp.asarray(triangles, dtype=cp.float64, order='C'),
                 offsets=cp.asarray(offsets), ids=cp.asarray(ids, dtype=cp.int32),
                 has_mesh=np.int32(mesh), nx=np.int32(nx), ny=np.int32(ny),
                 x0=np.float64(terrain_map['x_edges'][0]), y0=np.float64(terrain_map['y_edges'][0]),
                 resolution=np.float64(terrain_map['grid_resolution']),
                 ground=np.float64(terrain_map.get('ground_height', 0.)),
                 xedges=cp.asarray(terrain_map['x_edges'], dtype=cp.float64),
                 yedges=cp.asarray(terrain_map['y_edges'], dtype=cp.float64))
    cache[key] = (terrain_map, value)
    return value


class GpuLegEvaluator:
    """Fixed-leg buffers; fitness_paths(P,K,3) -> (P,) fitness.

    include_metrics=True also returns (P,8) columns named by METRIC_NAMES.
    Fixed-shape CUDA graphs replay the same arithmetic on the current stream.
    """
    def __init__(self, terrain_map, reference_paths, base_position, settings,
                 task_positions, path_point_count, maximum_length, population_size, *, reference_length):
        if not np.isfinite(maximum_length) or maximum_length<=0 or population_size<1:
            raise ValueError('maximum_length must be finite positive and population_size positive.')
        if not 2 <= path_point_count <= 256:
            raise ValueError('Resident GPU leg evaluation requires 2..256 path points.')
        from .functions import _length_reference
        self.reference_length = _length_reference(reference_length)
        self.cp = cp = cupy_module()
        self.settings = deepcopy(settings)
        self.K = path_point_count
        self.A = 3*(self.K-1)
        self.W = 1 << max(1, int(np.ceil(maximum_length/settings['collision_sample_step']) + self.K + 2)-1).bit_length()
        # Bounded scratch arrays, including long reference-path pair tiles.
        self.capacity = max(1, min(population_size, 64, 1_048_576//self.W))
        self.terrain = t = _resident_terrain(terrain_map)
        self.E = len(terrain_map['x_edges'])+len(terrain_map['y_edges'])+2
        if (self.K-1)*self.E>1_048_576:
            raise ValueError('GPU grid scratch too large for this leg; use scalar geometry backend.')
        self.capacity = min(self.capacity,max(1,1_048_576//((self.K-1)*self.E)))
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

    def _launch(self, name, size, arguments):
        _kernel(name, self.device)(((size+255)//256,), (256,), arguments)

    def _execute(self, p):
        """Device operations only; order and arithmetic match the scalar pipeline."""
        cp, s, t = self.cp, self.settings, self.terrain
        k, w, e = self.K, self.W, self.E
        P, K, W, E = map(np.int32, (p, k, w, e))
        self._launch('prepare_leg', p, (self.paths, P, K, self.tasks, self.nt, self.base,
            np.float64(s['base_exemption_radius']), np.float64(s['climb_reference_angle']),
            np.float64(s['turn_reference_angle']), self.compact, self.arcs, self.counts,
            self.meta, self.approaches, self.a0, self.a1, self.clip_counts))
        self._launch('build_queries', p*w, (self.arcs, self.counts, P, K, W,
                     np.float64(s['collision_sample_step']), self.queries))
        self.queries[:p].sort(axis=1)
        terrain_args = (t['grid'], t['raw'], t['triangles'], t['offsets'], t['ids'],
                        t['has_mesh'], t['nx'], t['ny'], t['x0'], t['y0'], t['resolution'], t['ground'])
        self._launch('sample_leg', p*w, (self.queries, self.compact, self.arcs, self.counts,
            P, K, W, *terrain_args, self.tasks, self.nt, np.float64(s['minimum_clearance']),
            np.float64(s['desired_clearance']), np.float64(s['maximum_clearance']),
            np.float64(s['height_reference']), self.values, self.masks))
        self._launch('integrate_threat', p*w, (self.queries, P, W, self.values, self.masks))
        self._launch('build_grid_cuts', p*(k-1)*e, (self.paths, P, K, t['xedges'],
            np.int32(len(t['xedges'])), t['yedges'], np.int32(len(t['yedges'])), self.cuts))
        self.cuts[:p*(k-1)].sort(axis=1)
        self._launch('grid_leg_cost', p*(k-1)*(e-1), (self.paths, self.cuts, self.approaches,
            P, K, E, *terrain_args, np.float64(s['minimum_clearance']),
            np.float64(s['height_reference']), self.grid_cost, self.grid_masks))
        self.minima[:p].fill(cp.inf)
        for ref, (b0, b1) in enumerate(self.references):
            if not len(b0):
                continue
            width = max(1, 1_048_576//(p*self.A))
            for first in range(0, len(b0), width):
                count = min(width, len(b0)-first)
                values = cp.empty((p, self.A, count), dtype=cp.float64)
                self._launch('batch_segment_squared', values.size,
                    (self.a0, self.a1, self.clip_counts, b0[first:first+count], b1[first:first+count],
                     P, np.int32(self.A), np.int32(count), values))
                cp.minimum(self.minima[:p, ref], values.min(axis=(1, 2)), out=self.minima[:p, ref])
        self._launch('finish_leg', p, (self.meta, self.values, self.masks, P, K, W, E,
            self.grid_cost, self.grid_masks, self.minima, np.int32(len(self.references)),
            np.float64(s['safe_distance']), np.float64((w-k)*s['collision_sample_step']), np.float64(self.reference_length), self.scores, self.components))

    def _capture_graph(self, p):
        cp = self.cp
        # Inputs/terrain may have been uploaded on another stream. This setup
        # fence is paid only once per batch size, outside stream capture.
        cp.cuda.get_current_stream().synchronize()
        pool = cp.cuda.MemoryPool()
        try:
            with cp.cuda.using_allocator(pool.malloc), self._capture_stream:
                self._execute(p)  # Warm kernels, sort/reduction workspaces and allocator.
                self._capture_stream.synchronize()
                self._capture_stream.begin_capture()
                try:
                    self._execute(p)
                except BaseException:
                    try:
                        self._capture_stream.end_capture()
                    except Exception:
                        pass  # Keep the original failure after invalid capture cleanup.
                    raise
                graph = self._capture_stream.end_capture()
        except BaseException:
            # A failed warm-up may already have queued writes on this private
            # stream. Finish them before releasing its pool or using fallback.
            try:
                self._capture_stream.synchronize()
            except Exception:
                pass
            raise
        # Thrust/reduction temporary addresses must not return to the global
        # pool while a graph still references them. Keep a private pool alive.
        return graph, pool

    def _evaluate(self, paths, include_metrics=False):
        cp, p = self.cp, len(paths)
        self.paths[:p].set(np.ascontiguousarray(paths, dtype=np.float64))
        state = _session.get()
        if p not in self._graphs:
            try:
                self._graphs[p] = self._capture_graph(p)
            except (cp.cuda.runtime.CUDARuntimeError, cp.cuda.memory.OutOfMemoryError) as error:
                # Unsupported/invalidated capture and extra graph-workspace OOM
                # can use the original device path. Other device errors surface.
                if not isinstance(error, cp.cuda.memory.OutOfMemoryError) and not 900 <= error.status <= 908:
                    raise
                self._graphs[p] = None
                if state is not None:
                    state['cuda_graph_fallbacks'] = state.get('cuda_graph_fallbacks', 0)+1
            else:
                if state is not None:
                    state['cuda_graph_captures'] = state.get('cuda_graph_captures', 0)+1
        captured = self._graphs[p]
        if captured is None:
            self._execute(p)
        else:
            captured[0].launch()
            if state is not None:
                state['cuda_graph_launches'] = state.get('cuda_graph_launches', 0)+1
        result = self.scores[:p].get()
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite GPU fitness or maximum_length sampling capacity exceeded.')
        state = _session.get()
        if state is not None:
            key = 'batch_fitness_calls' if p > 1 else 'single_fitness_calls'
            state[key] = state.get(key, 0)+1
            state['resident_fitness_candidates'] = state.get('resident_fitness_candidates', 0)+p
            state['maximum_fitness_batch'] = max(state.get('maximum_fitness_batch', 0), p)
        return (result, self.components[:p].get()) if include_metrics else result

    def fitness_paths(self, paths, include_metrics=False):
        paths = np.asarray(paths)
        if paths.dtype.kind not in 'iuf' or paths.ndim != 3 or paths.shape[1:] != (self.K, 3) or not np.isfinite(paths).all():
            raise ValueError(f'paths must be finite real (P,{self.K},3) arrays.')
        if not len(paths):
            return (np.empty(0), np.empty((0, 8))) if include_metrics else np.empty(0)
        rows = [self._evaluate(paths[first:first+self.capacity], include_metrics)
                for first in range(0, len(paths), self.capacity)]
        if include_metrics:
            return np.concatenate([row[0] for row in rows]), np.vstack([row[1] for row in rows])
        return np.concatenate(rows)
