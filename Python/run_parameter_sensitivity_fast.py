"""Opt-in fast runs for task_marginal + value_gate_explore only.

prepare: freeze 8 settings x 30 paired seeds without starting runs.
run: execute/resume pending cases in isolated processes; no automatic retries.
Old attempts remain available; invoking run again retries unfinished cases.
Task weights vary as designed. Path weights and final report weights stay fixed.
"""
import argparse,contextlib,copy,csv,hashlib,json,math,os,random,subprocess,sys,tempfile,time
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ALGORITHMS=dict(task='PairNet_dual_batch_task_marginal',path='PairNet_dual_value_gate_explore')
WEIGHTS=((.20,.45,.10,.20,.05),(.30,.30,.10,.20,.10),(.30,.30,.15,.15,.10),(.20,.20,.20,.20,.20))
FIELDS=('job','setting','seed_index','seed','task_weights','safe_distance_m','total_length_m','maximum_length_m',
        'final_cost_native','final_cost_reference','task_cost_native','terrain_feasible','separation_2m','separation_4m',
        'minimum_distance_m','task_FE','path_FE','total_FE','elapsed_seconds','output_directory')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    temporary.replace(path)

def source_hashes():
    files=[ROOT/name for name in ('main.py','scenario_config.py','validate_inputs.py','fast_runtime.py','run_parameter_sensitivity_fast.py')]
    for name in ('algorithm','path_planning','objective','terrain','task_allocation','terrain_matrix_task_cost_provider','output'):
        files.extend((ROOT/name).glob('*.py'))
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(files)}

def valid_weights(weights):
    if (not isinstance(weights,(list,tuple)) or len(weights)!=5 or
        any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in weights) or
        not math.isclose(sum(weights),1.,rel_tol=0.,abs_tol=1e-12)):
        raise ValueError('Expected five finite nonnegative task weights summing to one')
    return tuple(float(v) for v in weights)

@contextlib.contextmanager
def task_weights(weights):
    """Only the requested task scalarization changes; geometry is evaluated once."""
    import objective
    weights=valid_weights(weights);original=objective.task
    def weighted(sequences,provider,reference,settings):
        value,metrics=original(sequences,provider,reference,settings)
        if weights==WEIGHTS[0]:return value,metrics
        n=len(sequences);pairs=n*(n-1)//2;w=weights;m=metrics
        value=(w[0]*m['total_length']/reference['total_length']+
            w[1]*m['maximum_length']/reference['maximum_length']+
            w[2]*m['coefficient_of_variation']/math.sqrt(max(n-1,1))+
            w[3]*m['smoothness_cost']+w[4]*m['conflict_cost']/max(pairs,1)+1e6*m['constraint_violation'])
        return float(value),metrics
    objective.task=weighted
    try:yield
    finally:objective.task=original

def _restore_config(plan):
    config=copy.deepcopy(plan['config'])
    for stage in ('task','path'):
        if config[stage+'_optimizer']['max_evaluations']=='inf':config[stage+'_optimizer']['max_evaluations']=float('inf')
    return config

def prepare(output=None):
    import numpy as np
    from scenario_config import scenario_config
    from validate_inputs import validate_inputs
    scenario,config=scenario_config();validate_inputs(scenario,config)
    if config['algorithm']!=ALGORITHMS:raise ValueError('This entry supports task_marginal + value_gate_explore only')
    if config['objective'].get('compute_backend')!='gpu':raise ValueError('Fast experiment requires the existing GPU configuration')
    def plain(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return plain(x.item())
        if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return [plain(v) for v in x]
        if isinstance(x,float) and math.isinf(x):return 'inf'
        return x
    root=Path(output) if output else Path(config['output']['root']);root.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix='parameter_fast_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_',dir=root))
    rng=random.Random(20261107);seeds=[rng.getrandbits(32) for _ in range(30)]
    assert len(set(seeds))==30
    jobs=[]
    for w,weights in enumerate(WEIGHTS):
        for d in (2,4):
            setting=2*w+(1 if d==2 else 2)
            for index,seed in enumerate(seeds,1):
                jobs.append(dict(id=f'p{setting:02d}_s{index:02d}',setting=setting,seed_index=index,seed=seed,weights=list(weights),safe_distance=d))
    config['output']['figures']=False
    plan=dict(schema=1,scope='Only task_marginal + value_gate_explore; task weights vary, final weights fixed',
        scenario=plain(scenario),config=plain(config),seeds=seeds,jobs=jobs,source_hashes=source_hashes(),
        stl_sha256=digest(scenario['stl_file']),reference=dict(weights=list(WEIGHTS[0]),safe_distance=2),
        timing='Runtime acceleration is validated at identical settings; different weights intentionally change the task objective',
        figures='Full coordinates/results retained. Per-case plots disabled in this independent entry; normal entry unchanged.')
    write(folder/'plan.json',plan);(folder/'plan.sha256').write_text(digest(folder/'plan.json'),encoding='ascii')
    write(folder/'state.json',dict(status='prepared_not_started',completed=0,total=240))
    return folder

def verify(folder):
    folder=Path(folder).resolve();plan=read(folder/'plan.json')
    if digest(folder/'plan.json')!=(folder/'plan.sha256').read_text(encoding='ascii'):raise ValueError('Frozen plan changed')
    if plan['config']['algorithm']!=ALGORITHMS:raise ValueError('Unsupported algorithm pair')
    if source_hashes()!=plan['source_hashes']:raise ValueError('Source code changed after prepare; prepare a fresh plan')
    if digest(plan['scenario']['stl_file'])!=plan['stl_sha256']:raise ValueError('Frozen STL changed')
    if len(plan['jobs'])!=240 or len({j['id'] for j in plan['jobs']})!=240:raise ValueError('Expected 240 unique jobs')
    for j in plan['jobs']:
        valid_weights(j['weights'])
        if j['safe_distance'] not in (2,4) or j['seed']!=plan['seeds'][j['seed_index']-1]:raise ValueError('Invalid frozen case')
    return folder,plan

def completed(folder,plan):
    result=[]
    for j in plan['jobs']:
        case=folder/'cases'/j['id'];marker=case/'COMPLETE.json'
        if not marker.exists():continue
        m=read(marker);row=read(case/'row.json')
        if m.get('job')!=j['id'] or m.get('row_sha256')!=digest(case/'row.json') or row['seed']!=j['seed']:
            raise ValueError('Completed case seal mismatch: '+j['id'])
        result.append(row)
    return result

def save_summary(folder,rows):
    path=folder/'summary.csv';temporary=path.with_suffix('.csv.tmp')
    with temporary.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(sorted(rows,key=lambda r:r['job']))
    temporary.replace(path)

def worker(folder,jobid):
    folder,plan=verify(folder)
    jobs={j['id']:j for j in plan['jobs']}
    if jobid not in jobs:raise ValueError('Unknown frozen job ID')
    job=jobs[jobid];case=folder/'cases'/jobid;case.mkdir(parents=True,exist_ok=True)
    if (case/'COMPLETE.json').exists():raise ValueError('Case is already complete')
    attempt=Path(tempfile.mkdtemp(prefix='attempt_',dir=case));started=time.perf_counter()
    try:
        import matplotlib
        matplotlib.use('Agg')
        from main import main
        from fast_runtime import accelerated_runtime
        from objective.conflict import conflict_cost
        config=_restore_config(plan);config['random_seed']=job['seed'];config['objective']['safe_distance']=job['safe_distance']
        config['sensitivity_task_weights']=job['weights'];config['output']['root']=str(attempt/'raw')
        with accelerated_runtime(),task_weights(job['weights']):result=main(copy.deepcopy(plan['scenario']),config)
        m=result['final_metrics'];reference_cost=result['final_fitness']
        offline_queries=0
        if job['safe_distance']!=2:
            settings=dict(config['objective'],safe_distance=2.)
            cost,_,pairs=conflict_cost(result['final_paths'],result['scenario']['base_position'],settings)
            n=len(result['final_paths']);ref=result['reference']
            reference_cost=(.20*m['total_length']/ref['total_length']+.45*m['maximum_length']/ref['maximum_length']+
                .10*m['coefficient_of_variation']/math.sqrt(max(n-1,1))+.20*m['smoothness_cost']/ref['smoothness_cost']+
                .05*cost/max(pairs,1)+1e6*m['constraint_violation'])
            offline_queries=pairs
        minimum=m['minimum_inter_uav_distance'];counts=result['evaluation_counts']
        row=dict(job=jobid,setting=job['setting'],seed_index=job['seed_index'],seed=job['seed'],task_weights=json.dumps(job['weights']),
            safe_distance_m=job['safe_distance'],total_length_m=m['total_length'],maximum_length_m=m['maximum_length'],
            final_cost_native=result['final_fitness'],final_cost_reference=reference_cost,task_cost_native=result['task_fitness'],
            terrain_feasible=bool(m['feasible']),separation_2m=bool(minimum>=2-1e-9),separation_4m=bool(minimum>=4-1e-9),
            minimum_distance_m=minimum if math.isfinite(minimum) else None,
            task_FE=counts['task'],path_FE=counts['path'],total_FE=counts['total'],elapsed_seconds=time.perf_counter()-started,
            output_directory=result['output_directory'])
        if not all(math.isfinite(row[k]) for k in ('final_cost_native','final_cost_reference','task_cost_native','total_length_m','maximum_length_m')):
            raise ValueError('Nonfinite case result')
        write(attempt/'offline_evaluation.json',dict(reference_distance=2,additional_pair_distance_queries=offline_queries,online_search_feedback=False))
        write(case/'row.json',row);write(case/'COMPLETE.json',dict(job=jobid,row_sha256=digest(case/'row.json'),attempt=attempt.name))
    except BaseException as error:
        write(attempt/'FAILED.json',dict(error=type(error).__name__+': '+str(error)))
        raise

def run(folder,workers=1):
    if isinstance(workers,bool) or not isinstance(workers,int) or not 1<=workers<=4:raise ValueError('workers must be 1..4')
    folder,plan=verify(folder);lock=folder/'controller.lock'
    try:
        with lock.open('x',encoding='ascii') as f:f.write(str(os.getpid()))
    except FileExistsError:raise RuntimeError('Controller lock exists; check its PID before removing a stale lock') from None
    active={};failures=[];rows=[];started=time.perf_counter()
    try:
        rows=completed(folder,plan);done={r['job'] for r in rows};pending=[j for j in plan['jobs'] if j['id'] not in done]
        while pending or active:
            while pending and len(active)<workers:
                job=pending.pop(0);log=(folder/(job['id']+'.log')).open('a',encoding='utf-8')
                try:
                    proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'_worker',str(folder),job['id']],
                        stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                except BaseException:log.close();raise
                active[job['id']]=(proc,log)
            changed=False
            for jobid,(proc,log) in list(active.items()):
                code=proc.poll()
                if code is not None:
                    log.close();del active[jobid];changed=True
                    if code:failures.append(dict(job=jobid,exit_code=code))
            if changed or not (folder/'summary.csv').exists():
                rows=completed(folder,plan);save_summary(folder,rows)
                write(folder/'state.json',dict(status='running',completed=len(rows),total=240,active=list(active),failures=failures,workers=workers))
                print(f'completed {len(rows)}/240; active={list(active)}; failures={len(failures)}',flush=True)
            if pending or active:time.sleep(.25)
        rows=completed(folder,plan);save_summary(folder,rows)
        write(folder/'state.json',dict(status='complete' if len(rows)==240 else 'incomplete_with_failures',completed=len(rows),total=240,failures=failures,workers=workers,wall_seconds=time.perf_counter()-started))
        return 0 if len(rows)==240 else 1
    except BaseException:
        for proc,_ in active.values():
            if proc.poll() is None:proc.terminate()
        for proc,log in active.values():
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            log.close()
        try:rows=completed(folder,plan)
        except Exception:pass  # Preserve the original corruption/error and last validated summary.
        save_summary(folder,rows)
        write(folder/'state.json',dict(status='interrupted',completed=len(rows),total=240,failures=failures))
        raise
    finally:lock.unlink()

def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--output')
    p=sub.add_parser('run');p.add_argument('directory');p.add_argument('--workers',type=int,default=1)
    p=sub.add_parser('status');p.add_argument('directory')
    p=sub.add_parser('_worker',help=argparse.SUPPRESS);p.add_argument('directory');p.add_argument('job')
    args=parser.parse_args(argv)
    if args.command=='prepare':print(prepare(args.output));return 0
    if args.command=='run':return run(args.directory,args.workers)
    if args.command=='_worker':worker(args.directory,args.job);return 0
    folder,plan=verify(args.directory);print(json.dumps(dict(state=read(folder/'state.json'),sealed_completed=len(completed(folder,plan))),ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(cli())
