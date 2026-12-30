"""Saved-run comparisons on identical map extents; never reruns optimization."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.font_manager import FontProperties
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .plots import TERRAIN_CMAP, COLORS
from .occlusion import TerrainOcclusion, TerrainAwareLine

def failure_timing_report(failure):
    if 'timing' in failure:
        return dict(recorded=True,**failure['timing'],scope=failure['timing_scope'])
    return dict(recorded=False,total_seconds=None,
        allocation_optimizer_seconds=(failure.get('task_optimizer') or {}).get('elapsed_seconds'),
        scope='Historical run: only task optimizer time was saved. Full replanning latency is unknown.')


def _remaining(path, state):
    # Snapshot history has the exact interpolated event position at its end.
    k = len(state['history'])-1
    if k < len(path) and np.allclose(path[k],state['position'],atol=1e-8,rtol=0):
        return path[k:].copy()
    # Event inside an original segment inserts one point into the history.
    return np.vstack((state['position'],path[k:]))


def _full_replacement_paths(failure):
    """Keep flown history exactly; append the new suffix at its shared endpoint."""
    states = failure['snapshot']['uavs']
    future = failure['future_paths']
    if len(states) != len(future):
        raise ValueError('Require one future path per UAV')
    full = []
    for state, suffix in zip(states, future):
        history = np.asarray(state['history'], dtype=float)
        suffix = np.asarray(suffix, dtype=float)
        for path in (history, suffix):
            if path.ndim != 2 or path.shape[1] != 3 or not np.isfinite(path).all():
                raise ValueError('History and future paths must be finite (K,3) arrays')
        if state['failed'] and failure['snapshot']['event']['behavior'] == 'disappear' and len(suffix):
            raise ValueError('Disappeared UAV must have no future path')
        if len(history) and not np.allclose(history[-1],state['position'],atol=1e-7,rtol=0):
            raise ValueError('History must end at event position')
        if len(suffix) and not np.allclose(suffix[0],state['position'],atol=1e-7,rtol=0):
            raise ValueError('Future path must start at event position')
        full.append(np.vstack((history,suffix[1:])) if len(history) and len(suffix)
                    else (history if len(history) else suffix).copy())
    return full


def plot_failure_comparison(result, terrain_map, directory=None):
    failure = result.get('failure_replanning')
    if failure is None:
        return []
    original = result['final_paths']
    replacement = _full_replacement_paths(failure)
    if len(original) != len(replacement):
        raise ValueError('Original and replacement fleet sizes must match')
    event = failure['snapshot']['event']
    directory = Path(directory) if directory is not None else None
    font = FontProperties(family='Microsoft YaHei')
    tasks = np.asarray(result['scenario']['task_positions'])
    base = np.asarray(result['scenario']['base_position'])
    nodes = np.vstack((base,tasks))
    mesh = terrain_map['mesh_points'][terrain_map['mesh_faces']]
    heights = mesh[:,:,2].mean(axis=1)
    zmin,zmax = terrain_map['mesh_points'][:,2].min(),terrain_map['mesh_points'][:,2].max()
    norm = colors.Normalize(zmin-.5 if zmin==zmax else zmin,zmax+.5 if zmin==zmax else zmax)
    faces = TERRAIN_CMAP(norm(heights))
    points = np.vstack((terrain_map['mesh_points'],nodes,*[p for p in original+replacement if len(p)]))
    lo,hi = points.min(axis=0),points.max(axis=0)
    margin = np.maximum((hi-lo)*.03,.5);lo-=margin;hi+=margin
    title = '替换后的完整路径' if failure['accepted'] else '重规划未成功：已飞与保留路径'
    panels = [(original,'原完整路径'),(replacement,title)]
    handles = [Line2D([],[],color=COLORS[i%len(COLORS)],lw=3,label=f'UAV {i+1}') for i in range(len(original))]
    handles += [Line2D([],[],color='black',marker='o',ls='',label='任务点'),
                Line2D([],[],color='black',marker='*',markersize=10,ls='',label='基地'),
                Line2D([],[],color='#C40000',marker='X',markersize=9,ls='',label='失效位置')]
    projection = mesh[:,:,:2]
    a,b = projection[:,1]-projection[:,0],projection[:,2]-projection[:,0]
    visible = np.flatnonzero(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])>1e-12)
    order = visible[np.argsort(heights[visible],kind='stable')]
    top,axes = plt.subplots(1,2,figsize=(14,7),facecolor='white')
    for index,((paths,label),ax) in enumerate(zip(panels,axes)):
        ax.add_collection(PolyCollection(projection[order],facecolors=faces[order],
            edgecolors=(.08,.12,.16,.25),linewidths=.2,zorder=1))
        for uid,path in enumerate(paths):
            if len(path):ax.plot(path[:,0],path[:,1],color=COLORS[uid%len(COLORS)],lw=2.5,
                                solid_capstyle='round',label=f'UAV {uid+1}',zorder=4)
        ax.scatter(tasks[:,0],tasks[:,1],s=28,c='black',edgecolors='white',lw=.7,zorder=5)
        ax.scatter(*base[:2],s=140,marker='*',c='black',edgecolors='white',zorder=6)
        if index:ax.scatter(*event['position'][:2],s=130,marker='X',c='#C40000',edgecolors='white',zorder=7)
        ax.set(xlabel='X (m)',ylabel='Y (m)',xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]))
        ax.set_title(label,fontproperties=font,fontsize=15)
        ax.set_aspect('equal');ax.grid(alpha=.20)
    top.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=min(len(handles),6),
               frameon=False,prop=font)
    top.subplots_adjust(left=.06,right=.99,bottom=.14,top=.93,wspace=.16)
    figure = plt.figure(figsize=(15,7.5),facecolor='white')
    depth = TerrainOcclusion(mesh)
    for index,(paths,label) in enumerate(panels,1):
        ax = figure.add_subplot(1,2,index,projection='3d',computed_zorder=False)
        ax.set_proj_type('ortho')
        ax.add_collection3d(Poly3DCollection(mesh,facecolors=faces,edgecolors=(.08,.12,.16,.18),
            linewidths=.18,shade=True,lightsource=colors.LightSource(azdeg=315,altdeg=45),zorder=1))
        for uid,path in enumerate(paths):
            if len(path):ax.add_line(TerrainAwareLine(path,depth,color=COLORS[uid%len(COLORS)],lw=2.5,zorder=4))
        ax.add_line(TerrainAwareLine(tasks,depth,points_only=True,linestyle='None',marker='o',
            markersize=4.,color='black',markeredgecolor='white',markeredgewidth=.7,zorder=5))
        ax.add_line(TerrainAwareLine(base[None],depth,points_only=True,linestyle='None',marker='*',
            markersize=12.,color='black',markeredgecolor='white',markeredgewidth=1.,zorder=6))
        if index==2:ax.scatter(*event['position'],c='#C40000',marker='X',s=80,zorder=7)
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]),
               xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)')
        ax.set_title(label,fontproperties=font,fontsize=15)
        ax.set_box_aspect(hi-lo);ax.view_init(elev=40,azim=-55)
    figure.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.01),ncol=min(len(handles),6),
                  frameon=False,prop=font)
    figure.subplots_adjust(left=.02,right=.95,top=.94,bottom=.13,wspace=.12)
    if directory is not None:
        directory.mkdir(parents=True,exist_ok=True)
        top.savefig(directory/'failure_comparison_top.png',dpi=200,facecolor='white')
        figure.savefig(directory/'failure_comparison_3d.png',dpi=200,facecolor='white',bbox_inches='tight',pad_inches=.25)
    return [top,figure]
