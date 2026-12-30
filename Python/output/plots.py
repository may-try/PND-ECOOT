"""STL height colours, outlined routes, equal XYZ scale and 300-dpi PNGs."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .occlusion import TerrainOcclusion, TerrainAwareLine

COLORS=np.array([[1.,182/255,193/255],[.850,.325,.098],[.929,.694,.125],[.494,.184,.556],
                 [.466,.674,.188],[.301,.745,.933],[.635,.078,.184]])
TERRAIN_CMAP=colors.LinearSegmentedColormap.from_list(
    'terrain_height',['#2468B4','#3AA657','#FFE45B'])


def plot_run(result,terrain_map,directory=None):
    directory=Path(directory) if directory is not None else None
    mesh=terrain_map['mesh_points'][terrain_map['mesh_faces']]
    heights=mesh[:,:,2].mean(axis=1)
    minimum,maximum=terrain_map['mesh_points'][:,2].min(),terrain_map['mesh_points'][:,2].max()
    flat=maximum==minimum
    norm=colors.Normalize(minimum-.5 if flat else minimum,maximum+.5 if flat else maximum)
    height_cmap=colors.ListedColormap([TERRAIN_CMAP(0.)]) if flat else TERRAIN_CMAP
    facecolors=height_cmap(norm(heights))
    color_scale=cm.ScalarMappable(norm=norm,cmap=height_cmap)
    route_style=dict(linewidth=3.,solid_capstyle='round',zorder=4)
    nodes=np.vstack((result['scenario']['base_position'],result['scenario']['task_positions']))
    fig=plt.figure(figsize=(12,8),facecolor='white')
    # Route fragments use actual STL depth for the current camera view.
    # Surface, routes and nodes share exactly the same XYZ projection.
    ax=fig.add_subplot(111,projection='3d',computed_zorder=False)
    ax.set_proj_type('ortho')
    surface=Poly3DCollection(mesh,facecolors=facecolors,edgecolors=(.08,.12,.16,.18),
        linewidths=.18,shade=True,lightsource=colors.LightSource(azdeg=315,altdeg=45),zorder=1)
    ax.add_collection3d(surface)
    terrain_depth=TerrainOcclusion(mesh)
    route_lines=[]
    for m,path in enumerate(result['final_paths']):
        path=np.asarray(path)
        if len(path):
            line=TerrainAwareLine(path,terrain_depth,color=COLORS[m%len(COLORS)],label=f'UAV {m+1}',**route_style)
            ax.add_line(line);route_lines.append(line)
    if len(nodes)>1:
        ax.add_line(TerrainAwareLine(nodes[1:],terrain_depth,points_only=True,linestyle='None',
            marker='o',markersize=5.,color='black',markeredgecolor='white',markeredgewidth=.7,zorder=5))
    ax.add_line(TerrainAwareLine(nodes[:1],terrain_depth,points_only=True,linestyle='None',
        marker='*',markersize=13.,color='black',markeredgecolor='white',markeredgewidth=1.,zorder=6))
    ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Absolute Z (m)')
    ax.grid(True)
    points=np.vstack((terrain_map['mesh_points'],nodes,*[p for p in result['final_paths'] if len(p)]))
    lo,hi=points.min(axis=0),points.max(axis=0)
    margin=np.maximum((hi-lo)*.03,.5)
    limits=np.column_stack((lo-margin,hi+margin))
    ax.set_xlim(*limits[0]);ax.set_ylim(*limits[1]);ax.set_zlim(*limits[2])
    ax.set_box_aspect(limits[:,1]-limits[:,0])
    ax.view_init(elev=40,azim=-55)
    title=f"Fleet paths | terrain feasible: {int(result['final_metrics']['feasible'])} | minimum separation: {result['final_metrics']['minimum_inter_uav_distance']:.2f} m"
    ax.set_title(title,pad=14)
    if route_lines:fig.legend(route_lines,[line.get_label() for line in route_lines],loc='upper left',bbox_to_anchor=(.79,.87),ncol=2 if len(route_lines)>4 else 1)
    cax=fig.add_axes([.84,.23,.025,.39])
    colorbar=fig.colorbar(color_scale,cax=cax,label='Terrain elevation (m)')
    if flat:colorbar.set_ticks([minimum])
    fig.text(.4,.04,'Hidden route sections are faint; star = base, circles = tasks.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.01,right=.79,top=.89,bottom=.09)
    if directory is not None:
        fig.savefig(directory/'paths_3d.png',dpi=300,facecolor='white')
        top,tx=plt.subplots(figsize=(11,8),facecolor='white')
        # The highest visible STL faces must cover lower faces in a top view;
        # vertical faces have zero projected area and cannot describe the roof.
        projected=mesh[:,:,:2]
        a,b=projected[:,1]-projected[:,0],projected[:,2]-projected[:,0]
        visible=np.flatnonzero(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])>1e-12)
        order=visible[np.argsort(heights[visible],kind='stable')]
        tx.add_collection(PolyCollection(projected[order],facecolors=facecolors[order],
            edgecolors=(.08,.12,.16,.25),linewidths=.2,antialiaseds=True,zorder=1))
        for m,path in enumerate(result['final_paths']):
            if len(path):tx.plot(path[:,0],path[:,1],color=COLORS[m%len(COLORS)],label=f'UAV {m+1}',**route_style)
        if len(nodes)>1:tx.scatter(nodes[1:,0],nodes[1:,1],s=28,c='black',edgecolors='white',linewidths=.7,zorder=5)
        tx.scatter(*nodes[0,:2],s=130,marker='*',c='black',edgecolors='white',linewidths=1.,zorder=6)
        tx.set(xlabel='X (m)',ylabel='Y (m)',title='Top view',xlim=limits[0],ylim=limits[1])
        tx.set_aspect('equal',adjustable='box');tx.grid(True,alpha=.25)
        if tx.lines:top.legend(tx.lines,[line.get_label() for line in tx.lines],loc='upper left',bbox_to_anchor=(.8,.88),ncol=2 if len(tx.lines)>4 else 1)
        top.subplots_adjust(left=.08,right=.77,top=.91,bottom=.1)
        top_cax=top.add_axes([.84,.23,.025,.39])
        top_colorbar=top.colorbar(color_scale,cax=top_cax,label='Terrain elevation (m)')
        if flat:top_colorbar.set_ticks([minimum])
        top.savefig(directory/'paths_top.png',dpi=300,facecolor='white');plt.close(top)
        curve,cx=plt.subplots(facecolor='white')
        cx.plot([r['round_id'] for r in result['rounds']],[r['task_fitness'] for r in result['rounds']],'-o',linewidth=1.5,color=(0,.447,.741))
        cx.set(xlabel='Feedback round',ylabel='Task objective (round-specific matrix)');cx.grid(True)
        curve.tight_layout();curve.savefig(directory/'feedback_objective.png',dpi=150);plt.close(curve)
    if result.get('failure_replanning') is not None:
        from .failure_plots import plot_failure_comparison
        plot_failure_comparison(result,terrain_map,directory)
    return fig
