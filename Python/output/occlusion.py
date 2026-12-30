"""View-dependent STL occlusion for Matplotlib route and node artists.

Only display segments are subdivided (at most 1.5 pixels each); stored XYZ is
copied and never changed. Occlusion uses barycentric triangle depth at the
fragment midpoint and is recalculated by draw() after a camera/view change.
"""
import numpy as np
from matplotlib import colors, patheffects
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3D


class TerrainOcclusion:
    """One projected-triangle cache per axes, shared by all routes and nodes."""
    def __init__(self,triangles):
        if np.iscomplexobj(triangles):raise ValueError('STL triangles must be real.')
        self.triangles=np.asarray(triangles,dtype=float).copy()
        if self.triangles.ndim!=3 or self.triangles.shape[1:]!=(3,3) or not np.isfinite(self.triangles).all():
            raise ValueError('STL triangles must have finite shape (N,3,3).')
        self._matrix_key=None
        self.projected=np.empty((0,3,3))

    def update(self,matrix):
        key=np.asarray(matrix).tobytes()
        if key==self._matrix_key:return
        vertices=self.triangles.reshape(-1,3)
        projected=np.column_stack(proj3d.proj_transform(*vertices.T,matrix)).reshape(-1,3,3)
        a,b,c=projected[:,0],projected[:,1],projected[:,2]
        denominator=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1])
        valid=np.isfinite(projected).all(axis=(1,2)) & (np.abs(denominator)>1e-14)
        self.projected=projected[valid]
        self.denominator=denominator[valid]
        self.lower=self.projected[:,:,:2].min(axis=1)
        self.upper=self.projected[:,:,:2].max(axis=1)
        self._matrix_key=key

    def visible(self,points,matrix):
        """Return one visibility flag per finite projected XYZ point.

        Lower projected Z is nearer to the viewer. Coplanar contacts stay
        visible; edge-on/zero-area triangles cannot cover a screen region.
        """
        if np.iscomplexobj(points):raise ValueError('Projected points must be real.')
        points=np.asarray(points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise ValueError('Projected points must have finite shape (N,3).')
        self.update(matrix)
        blocked=np.zeros(len(points),dtype=bool)
        if len(self.projected)==0:return ~blocked
        a,b,c=self.projected[:,0],self.projected[:,1],self.projected[:,2]
        for start in range(0,len(points),512):
            chunk=points[start:start+512]
            candidates=((chunk[:,None,0]>=self.lower[None,:,0]-1e-12)&
                        (chunk[:,None,0]<=self.upper[None,:,0]+1e-12)&
                        (chunk[:,None,1]>=self.lower[None,:,1]-1e-12)&
                        (chunk[:,None,1]<=self.upper[None,:,1]+1e-12))
            pi,ti=np.nonzero(candidates)
            if not len(pi):continue
            dx,dy=chunk[pi,0]-c[ti,0],chunk[pi,1]-c[ti,1]
            wa=((b[ti,1]-c[ti,1])*dx+(c[ti,0]-b[ti,0])*dy)/self.denominator[ti]
            wb=((c[ti,1]-a[ti,1])*dx+(a[ti,0]-c[ti,0])*dy)/self.denominator[ti]
            wc=1-wa-wb
            inside=(wa>=-1e-10)&(wb>=-1e-10)&(wc>=-1e-10)
            depth=wa*a[ti,2]+wb*b[ti,2]+wc*c[ti,2]
            tolerance=64*np.finfo(float).eps*np.maximum(1.,np.maximum(np.abs(depth),np.abs(chunk[pi,2])))
            hidden=inside&(depth<chunk[pi,2]-tolerance)
            blocked[start+pi[hidden]]=True
        return ~blocked


def _segment_vertices(points,mask):
    # Preserve continuous runs instead of adding a rounded cap to every
    # display fragment. NaNs separate only genuine visibility transitions.
    changes=np.diff(np.r_[False,mask,False].astype(np.int8))
    starts,ends=np.flatnonzero(changes==1),np.flatnonzero(changes==-1)
    if not len(starts):return np.empty((0,3))
    pieces=[]
    for start,end in zip(starts,ends):
        pieces.extend((points[start:end+1],np.full((1,3),np.nan)))
    return np.vstack(pieces)


class TerrainAwareLine(Line3D):
    """Clear foreground and faint, softened background portions of one route."""
    def __init__(self,points,terrain,*,points_only=False,**kwargs):
        if np.iscomplexobj(points):raise ValueError('Artist coordinates must be real.')
        self.source_points=np.asarray(points,dtype=float).copy()
        if self.source_points.ndim!=2 or self.source_points.shape[1]!=3 or not np.isfinite(self.source_points).all():
            raise ValueError('Artist coordinates must have finite shape (N,3).')
        self.terrain=terrain
        self.points_only=points_only
        self._view_key=None
        self.last_visibility=np.empty(0,dtype=bool)
        super().__init__(*self.source_points.T,**kwargs)

    def _prepare(self):
        matrix=self.axes.M
        transform=self.axes.transData.get_affine().get_matrix()
        key=(matrix.tobytes(),transform.tobytes())
        if key==self._view_key:return
        points=self.source_points
        if len(points)==0:
            self._front=self._back=points
            self.last_visibility=np.empty(0,dtype=bool)
        elif self.points_only or len(points)==1:
            projected=np.column_stack(proj3d.proj_transform(*points.T,matrix))
            self.last_visibility=self.terrain.visible(projected,matrix)
            self._front,self._back=points[self.last_visibility],points[~self.last_visibility]
        else:
            projected=np.column_stack(proj3d.proj_transform(*points.T,matrix))
            pixels=self.axes.transData.transform(projected[:,:2])
            count=np.maximum(1,np.ceil(np.linalg.norm(np.diff(pixels,axis=0),axis=1)/1.5).astype(int))
            indices=np.repeat(np.arange(len(points)-1),count)
            offsets=np.repeat(np.r_[0,np.cumsum(count[:-1])],count)
            fraction=(np.arange(len(indices))-offsets)/count[indices]
            fragments=points[indices]+fraction[:,None]*(points[indices+1]-points[indices])
            fragments=np.vstack((fragments,points[-1]))
            midpoints=(fragments[:-1]+fragments[1:])/2
            projected_midpoints=np.column_stack(proj3d.proj_transform(*midpoints.T,matrix))
            self.last_visibility=self.terrain.visible(projected_midpoints,matrix)
            self._front=_segment_vertices(fragments,self.last_visibility)
            self._back=_segment_vertices(fragments,~self.last_visibility)
        self._view_key=key

    def draw(self,renderer):
        if not self.get_visible():return
        self._prepare()
        alpha,width,effects=self.get_alpha(),self.get_linewidth(),self.get_path_effects()
        try:
            if len(self._back):
                Line3D.set_data_3d(self,*self._back.T)
                self.set_alpha(.25)
                self.set_linewidth(max(1.,width*.55))
                # A weak broad halo softens only hidden portions; no white edge.
                self.set_path_effects([patheffects.Stroke(linewidth=width+2.,
                    foreground=colors.to_rgba(self.get_color(),.07)),patheffects.Normal()])
                super().draw(renderer)
            if len(self._front):
                Line3D.set_data_3d(self,*self._front.T)
                self.set_alpha(alpha)
                self.set_linewidth(width)
                self.set_path_effects(effects)
                super().draw(renderer)
        finally:
            Line3D.set_data_3d(self,*self.source_points.T)
            self.set_alpha(alpha);self.set_linewidth(width);self.set_path_effects(effects)
        self.stale=False
