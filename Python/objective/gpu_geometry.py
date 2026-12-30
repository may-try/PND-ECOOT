"""FP64 CUDA geometry kernels; algorithm state and RNG remain on the CPU.

Kernels use no fused multiply-add or fast-math. Per-main-run terrain buffers
are scoped by ContextVar and never included in saved scientific results.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import warnings
from pathlib import Path
import sysconfig

import numpy as np

_session = ContextVar('uav_gpu_geometry_session', default=None)


@contextmanager
def computation_session():
    """Own temporary GPU buffers/counters for one run, including exceptions."""
    token = _session.set({'terrains': {}, 'distance_calls': 0, 'height_calls': 0,
                          'distance_pairs': 0, 'height_points': 0})
    try:
        yield
    finally:
        _session.reset(token)


@lru_cache(maxsize=1)
def cupy_module():
    # CuPy 14.2 reports no single CUDA root for the intentionally split
    # CUDA-12 component wheels. Their NVRTC/header paths are detected correctly.
    runtime = Path(sysconfig.get_path('purelib')) / 'nvidia' / 'cuda_runtime'
    nvrtc = runtime.parent / 'cuda_nvrtc'
    try:
        with warnings.catch_warnings():
            if (runtime / 'include').is_dir() and nvrtc.is_dir():
                warnings.filterwarnings('ignore', message=r'CUDA path could not be detected\..*',
                                        category=UserWarning, module=r'cupy\._environment')
            import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError('No CUDA device was detected.')
        return cp
    except Exception as error:
        raise RuntimeError('GPU backend unavailable; select compute_backend="cpu" '
                           'or install requirements-gpu.txt. ' + str(error)) from error


def validate_backend(backend):
    if backend not in ('cpu', 'gpu'):
        raise ValueError('compute_backend must be "cpu" or "gpu".')
    if backend == 'gpu':
        cupy_module()


def runtime_info():
    state = _session.get()
    info = {key: value for key, value in (state or {}).items() if key != 'terrains'}
    if info.get('distance_calls', 0) or info.get('height_calls', 0) or info.get('resident_fitness_candidates', 0):
        cp = cupy_module()
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        info.update(gpu=props['name'].decode(), cupy_version=cp.__version__,
                    cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), precision='float64')
    return info


_DISTANCE_SOURCE = r'''
#define DBL_MIN 2.2250738585072014e-308
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
struct V { double x, y, z; };
__device__ V add(V a,V b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
__device__ V sub(V a,V b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
__device__ V mul(V a,double s) { return {a.x*s,a.y*s,a.z*s}; }
__device__ double dot(V a,V b) { return (a.x*b.x+a.y*b.y)+a.z*b.z; }
__device__ V cross(V a,V b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
__device__ V read(const double* a,long long k) { return {a[3*k],a[3*k+1],a[3*k+2]}; }
__device__ double endpoint(V offset,V direction) {
    double ratio=dot(offset,direction)/fmax(dot(direction,direction),DBL_MIN);
    ratio=fmin(1.0,fmax(0.0,ratio));
    V residual=sub(offset,mul(direction,ratio));
    return dot(residual,residual);
}
extern "C" __global__ void segment_squared(
 const double* a0,const double* a1,const double* b0,const double* b1,
 long long na,long long nb,double* out) {
    long long k=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=na*nb) return;
    long long i=k/nb,j=k%nb;
    V p=read(a0,i),q=read(b0,j);
    V u=sub(read(a1,i),p),v=sub(read(b1,j),q),w=sub(p,q);
    V uv=cross(u,v);
    double denominator=dot(uv,uv),best=INFINITY;
    if(denominator>DBL_MIN) {
        double s=dot(cross(v,w),uv)/denominator;
        double t=dot(cross(u,w),uv)/denominator;
        if(s>=0.0 && s<=1.0 && t>=0.0 && t<=1.0) {
            V residual=sub(add(w,mul(u,s)),mul(v,t));
            best=dot(residual,residual);
        }
    }
    best=fmin(best,endpoint(w,v));
    best=fmin(best,endpoint(add(w,u),v));
    best=fmin(best,endpoint(mul(w,-1.0),u));
    best=fmin(best,endpoint(add(mul(w,-1.0),v),u));
    out[k]=best;
}
'''

_HEIGHT_SOURCE = r'''
#define NAN __longlong_as_double(0x7ff8000000000000LL)
extern "C" __global__ void sample_grid(
 const double* xy,const double* terrain,long long n,int nx,int ny,
 double x0,double y0,double step,double* height,unsigned char* inside) {
    long long k=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n) return;
    double x=xy[2*k],y=xy[2*k+1];
    double u=(x-x0)/step,v=(y-y0)/step;
    bool valid=isfinite(x)&&isfinite(y)&&u>=0.0&&u<=nx&&v>=0.0&&v<=ny;
    inside[k]=(unsigned char)valid;
    if(!valid) { height[k]=NAN; return; }
    int col=(int)fmin(nx-1.0,fmax(0.0,floor(u)));
    int row=(int)fmin(ny-1.0,fmax(0.0,floor(v)));
    bool onx=fabs(u-nearbyint(u))<1e-9&&u<nx;
    bool ony=fabs(v-nearbyint(v))<1e-9&&v<ny;
    double h=terrain[(long long)row*nx+col];
    for(int dx=0;dx<2;++dx) for(int dy=0;dy<2;++dy) {
        int c=col-dx*onx,r=row-dy*ony;
        if(c>=0&&r>=0) {
            double z=terrain[(long long)r*nx+c];
            // NumPy maximum propagates NaN; fmax alone would not.
            h=(isnan(h)||isnan(z))?NAN:fmax(h,z);
        }
    }
    height[k]=h;
}
'''


@lru_cache(maxsize=8)
def _kernel(name, device):
    cp = cupy_module()
    source = _DISTANCE_SOURCE if name == 'segment_squared' else _HEIGHT_SOURCE
    with cp.cuda.Device(device):
        return cp.RawKernel(source, name, options=('--std=c++11', '--fmad=false'))


def gpu_minimum_squared(a0, a1, b0, b1):
    """Exact pairwise segment formula in bounded CUDA tiles; returns float."""
    cp = cupy_module()
    kernel = _kernel('segment_squared', cp.cuda.runtime.getDevice())
    aa0, aa1, bb0, bb1 = [cp.asarray(value, dtype=cp.float64, order='C')
                         for value in (a0, a1, b0, b1)]
    best = float('inf')
    # One million FP64 outputs is 8 MiB; no O(K^2) geometry temporaries.
    for first in range(0, len(a0), 1024):
        na = min(1024, len(a0) - first)
        width = max(1, 1_048_576 // na)
        for second in range(0, len(b0), width):
            nb = min(width, len(b0) - second)
            output = cp.empty(na * nb, dtype=cp.float64)
            kernel(((na * nb + 255) // 256,), (256,),
                   (aa0[first:first + na], aa1[first:first + na],
                    bb0[second:second + nb], bb1[second:second + nb],
                    np.int64(na), np.int64(nb), output))
            best = min(best, float(output.min().get()))
            if best < 1e-18:
                break
        if best < 1e-18:
            break
    state = _session.get()
    if state is not None:
        state['distance_calls'] += 1
        state['distance_pairs'] += len(a0) * len(b0)
    return best


def gpu_sample_height(terrain_map, xy, use_inflated=True):
    """FP64 grid query; caller validates xy and chooses suitable batch size."""
    cp = cupy_module()
    device = cp.cuda.runtime.getDevice()
    field = 'elevation' if use_inflated else 'raw_elevation'
    data = terrain_map[field]
    state = _session.get()
    key = (id(terrain_map), field, device)
    cache = state['terrains'] if state is not None else {}
    # Session maps are immutable run-local inputs. No persistent/global cache.
    if key not in cache:
        cache[key] = (terrain_map, cp.asarray(data, dtype=cp.float64, order='C'))
    terrain_gpu = cache[key][1]
    points = cp.asarray(xy, dtype=cp.float64, order='C')
    height = cp.empty(len(xy), dtype=cp.float64)
    inside = cp.empty(len(xy), dtype=cp.uint8)
    ny, nx = data.shape
    kernel = _kernel('sample_grid', device)
    kernel(((len(xy) + 255) // 256,), (256,),
           (points, terrain_gpu, np.int64(len(xy)), np.int32(nx), np.int32(ny),
            np.float64(terrain_map['x_edges'][0]), np.float64(terrain_map['y_edges'][0]),
            np.float64(terrain_map['grid_resolution']), height, inside))
    if state is not None:
        state['height_calls'] += 1
        state['height_points'] += len(xy)
    return height.get(), inside.get().astype(bool)
