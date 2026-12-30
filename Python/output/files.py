"""Per-run atomic output commit, strict JSON and compressed numeric storage."""
import copy
import csv
import json
import math
from pathlib import Path
import tempfile
from datetime import datetime, timezone, timedelta
import numpy as np
from .plots import plot_run


def _pack(value,arrays,prefix='root'):
    if isinstance(value,np.ndarray):
        arrays[prefix]=value
        return {'__array__':prefix}
    if isinstance(value,np.generic):return _pack(value.item(),arrays,prefix)
    if isinstance(value,dict):return {str(k):_pack(v,arrays,prefix+'.'+str(k)) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_pack(v,arrays,prefix+'.'+str(i)) for i,v in enumerate(value)]
    if isinstance(value,float) and not math.isfinite(value):
        return {'__nonfinite__':'NaN' if math.isnan(value) else ('Infinity' if value>0 else '-Infinity')}
    if isinstance(value,Path):return str(value)
    return value


def _unpack(value,arrays):
    if isinstance(value,dict):
        if set(value)=={'__array__'}:return arrays[value['__array__']].copy()
        if set(value)=={'__nonfinite__'}:return float(value['__nonfinite__'])
        return {k:_unpack(v,arrays) for k,v in value.items()}
    if isinstance(value,list):return [_unpack(v,arrays) for v in value]
    return value


def _plain(value):
    if isinstance(value,np.ndarray):return _plain(value.tolist())
    if isinstance(value,np.generic):return _plain(value.item())
    if isinstance(value,dict):return {str(k):_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def _csv(path,fields,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def save_run(result,terrain_map,settings):
    root=Path(settings['root'])
    root.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='partial_',dir=root))
    token=staging.name.removeprefix('partial_')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    directory=root/f'run_{stamp}_{token}'
    try:
        record=dict(result,output_directory=str(directory))
        arrays={}
        packed=_pack({'result':record,'terrain_map':terrain_map},arrays)
        (staging/'result.json').write_text(json.dumps(packed,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
        np.savez_compressed(staging/'result_arrays.npz',**arrays)
        summary={k:record[k] for k in ['final_fitness','task_fitness','final_metrics','stop_reason','converged','elapsed_seconds','task_sequences']}
        summary.update(compute_backend=record['config']['objective'].get('compute_backend','cpu'),
            computation_info=record.get('computation_info',{}),
            evaluation_counts=record.get('evaluation_counts'),
            round_count=len(record['rounds']),random_seed=record['config']['random_seed'],
            selected_round_id=record.get('selected_round_id',len(record['rounds'])),
            interpolation_method=record.get('interpolation_method','pchip'),
            algorithm_task=record['config']['algorithm']['task'],algorithm_path=record['config']['algorithm']['path'],
            stl_file=record['scenario']['stl_file'],effective_inflation_radius=terrain_map['effective_inflation_radius'],
            height_definition=('Absolute Z; input_scenario preserves requested coordinates; scenario and all planned paths use endpoints raised to inflated terrain + minimum clearance.'
                if 'input_scenario' in record else 'Absolute Z; cruise clearance uses inflated highest terrain. Explicit task vertical approaches use exact STL nonpenetration.'),
            node_numbering='Base node 0; task k is node k; UAV IDs 1..M.',
            nonfinite_summary_values='null means no finite measurement, e.g. no nonexempt UAV pair.')
        failure=record.get('failure_replanning')
        if failure is not None:
            summary['failure_replanning']={key:failure[key] for key in ('accepted','reason','evaluation_counts')}
            summary['failure_replanning']['event']=failure['snapshot']['event']
            for key in ('path_method','path_profile','rejected_candidate_metrics'):
                if key in failure:summary['failure_replanning'][key]=failure[key]
            from .failure_plots import failure_timing_report
            timing=failure_timing_report(failure)
            summary['failure_replanning']['timing']=timing
            (staging/'failure_timing.json').write_text(json.dumps(timing,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
            (staging/'failure_event.json').write_text(json.dumps(_plain(summary['failure_replanning']),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
            np.savetxt(staging/'failure_task_order_matrix.csv',failure['task_order_matrix'],delimiter=',',fmt='%d')
            _csv(staging/'failure_task_allocation.csv',['task_id','status_at_failure','uav_id'],
                [dict(task_id=i+1,status_at_failure=status,uav_id=int(failure['assignment'][i]))
                 for i,status in enumerate(failure['snapshot']['task_statuses'])])
            for uid,path in enumerate(failure['future_paths'],1):
                np.savetxt(staging/f'failure_uav_{uid}_future_path.csv',path,delimiter=',',header='x,y,z',comments='')
        (staging/'summary.json').write_text(json.dumps(_plain(summary),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
        state=record['matrix_state']
        for key in ['initial_distance_matrix','distance_matrix','feasible_matrix','observation_count','success_count','failure_count','best_feasible_length']:
            np.savetxt(staging/(key+'.csv'),state[key],delimiter=',')
        _csv(staging/'task_allocation.csv',['task_id','uav_id'],[dict(task_id=k,uav_id=int(m)) for k,m in enumerate(record['assignment'],1)])
        fields=['round_id','task_fitness','matrix_relative_change','objective_relative_change','stable_sequence_count','all_legs_feasible','two_cycle_oscillation',
                'final_fitness','accepted_as_best','best_round_id','best_final_fitness']
        _csv(staging/'feedback_rounds.csv',fields,[{key:r.get(key) for key in fields} for r in record['rounds']])
        fields=['round_id','uav_id','leg_index','from_node','to_node','length','fitness','feasible','constraint_violation','used_baseline','evaluations']
        _csv(staging/'leg_observations.csv',fields,[{key:r[key] for key in fields} for r in record['leg_records']])
        selection_rows=[]
        optimizers=[('任务分配',r.get('round_id',''),'','',r.get('task_optimizer')) for r in record['rounds']]
        optimizers.extend(('航段规划',r.get('round_id',''),r.get('uav_id',''),r.get('leg_index',''),r.get('optimizer')) for r in record['leg_records'])
        for stage,round_id,uav_id,leg_index,optimizer in optimizers:
            if optimizer is None:continue
            for role,label in [('follower','跟随者'),('leader','领导者')]:
                stats=optimizer.get('diagnostics',{}).get(role,{})
                if 'network_selected_improvements' not in stats:continue
                network_rate=stats.get('network_selected_improvement_rate')
                random_rate=stats.get('random_selected_improvement_rate')
                selection_rows.append(dict(优化阶段=stage,反馈轮次=round_id,无人机编号=uav_id,航段序号=leg_index,
                    个体类型=label,改善比较基准='更新前的个体分数' if role=='follower' else '历史全局最优分数',
                    网络选点次数=stats['network_selection_count'],网络改善次数=stats['network_selected_improvements'],
                    网络改善率_百分比='' if network_rate is None or not math.isfinite(network_rate) else 100*network_rate,
                    随机选点次数=stats['random_selection_count'],随机改善次数=stats['random_selected_improvements'],
                    随机改善率_百分比='' if random_rate is None or not math.isfinite(random_rate) else 100*random_rate))
        if selection_rows:
            with (staging/'selection_statistics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(selection_rows[0]))
                writer.writeheader();writer.writerows(selection_rows)
        for m,path in enumerate(record['final_paths'],1):
            np.savetxt(staging/f'uav_{m}_path.csv',path,delimiter=',',header='x_m,y_m,z_absolute_m',comments='')
        if settings['figures']:plot_run(record,terrain_map,staging)
        project_directory=str(Path(__file__).resolve().parents[1]).replace('%','%%')
        viewer_script=f'''@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
rem Open only the saved run beside this script, without rerunning optimization.
set "project_directory={project_directory}"
set "result_directory=%~dp0."
if not exist "%project_directory%\\.venv\\Scripts\\python.exe" goto missing_environment
if not exist "%result_directory%\\result.json" goto invalid_result
if not exist "%result_directory%\\result_arrays.npz" goto invalid_result
"%project_directory%\\.venv\\Scripts\\python.exe" "%project_directory%\\view_run.py" "%result_directory%"
if errorlevel 1 goto viewer_failed
exit /b 0

:missing_environment
echo Project Python environment is missing: "%project_directory%\\.venv\\Scripts\\python.exe"
goto failed

:invalid_result
echo The selected folder must contain result.json and result_arrays.npz: "%result_directory%"
goto failed

:viewer_failed
echo Opening the 3D result failed. See the error above.

:failed
pause
exit /b 1
'''
        (staging/'打开本次三维结果.cmd').write_bytes(viewer_script.replace('\n','\r\n').encode('utf-8'))
        staging.rename(directory)
    except BaseException as error:
        # Interruptions also preserve a visibly incomplete directory, never a run_*.
        if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
        raise RuntimeError(f'Output failed; partial data retained at {staging}: {error}') from error
    return directory


def load_run(directory):
    """Reconstruct numeric arrays without pickle or executable serialized objects."""
    directory=Path(directory)
    packed=json.loads((directory/'result.json').read_text(encoding='utf-8'))
    with np.load(directory/'result_arrays.npz',allow_pickle=False) as arrays:
        data=_unpack(packed,arrays)
    return data['result'],data['terrain_map']
