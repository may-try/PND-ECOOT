"""Independent 4/6/8-process dispatcher; use the original frozen workers.

No changes to the 240-case plan, objective, accelerators, or algorithm files.
Completed cases are reused after checking their existing seals.
"""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import run_parameter_sensitivity_fast as base

ROOT=Path(base.__file__).resolve().parent
SUPPORTED=(1,2,4,6,8)

def _stop(proc):
    """Stop only a child tree created and still owned by this dispatcher."""
    if proc.poll() is not None:return
    if os.name=='nt':
        result=subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode and proc.poll() is None:raise RuntimeError('Cannot stop owned worker tree '+str(proc.pid))
    else:proc.terminate()
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()

def run(folder,workers):
    if isinstance(workers,bool) or not isinstance(workers,int) or workers not in SUPPORTED:raise ValueError('workers must be 1,2,4,6,8')
    folder,plan=base.verify(folder);lock=folder/'controller.lock'
    try:
        with lock.open('x',encoding='ascii') as f:f.write(str(os.getpid()))
    except FileExistsError:raise RuntimeError('Controller lock exists; never start two dispatchers for one plan') from None
    active={};failures=[];rows=[];started=time.perf_counter();keep_lock=False
    dispatcher_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    def refresh(status):
        nonlocal rows
        rows=base.completed(folder,plan);base.save_summary(folder,rows)
        base.write(folder/'state.json',dict(status=status,completed=len(rows),total=len(plan['jobs']),
            active=list(active),workers=workers,failures=failures,dispatcher='independent_parallel',
            dispatcher_sha256=dispatcher_sha,started=stamp,wall_seconds=time.perf_counter()-started))
    try:
        rows=base.completed(folder,plan);done={r['job'] for r in rows};pending=[j for j in plan['jobs'] if j['id'] not in done]
        base.write(folder/('dispatch_'+stamp.replace(':','').replace('+','_')+'.json'),
            dict(workers=workers,started=stamp,dispatcher_sha256=dispatcher_sha,reused_completed=sorted(done),
                 note='Dispatcher-only change. Original frozen worker and per-case RNG/FE stay unchanged.'))
        refresh('running')
        while pending or active:
            changed=False
            while pending and len(active)<workers:
                job=pending.pop(0);jobid=job['id'];log=(folder/(jobid+'.log')).open('a',encoding='utf-8')
                try:
                    proc=subprocess.Popen([sys.executable,str(Path(base.__file__).resolve()),'_worker',str(folder),jobid],
                        stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                except BaseException:log.close();raise
                active[jobid]=(proc,log);changed=True
                base.write(folder/'cases'/jobid/'dispatch.json',dict(workers=workers,pid=proc.pid,
                    started=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),dispatcher_sha256=dispatcher_sha))
            for jobid,(proc,log) in list(active.items()):
                code=proc.poll()
                if code is not None:
                    log.close();del active[jobid];changed=True
                    if code:failures.append(dict(job=jobid,exit_code=code))
            if changed:
                refresh('running');print(f'completed {len(rows)}/{len(plan["jobs"])}; active={len(active)}; workers={workers}; failures={len(failures)}',flush=True)
            if pending or active:time.sleep(.25)
        refresh('complete' if len(base.completed(folder,plan))==len(plan['jobs']) else 'incomplete_with_failures')
        return 0 if len(rows)==len(plan['jobs']) else 1
    except BaseException:
        cleanup_errors=[];still_active={}
        for jobid,(proc,log) in active.items():
            try:_stop(proc)
            except Exception as error:
                cleanup_errors.append(dict(job=jobid,pid=proc.pid,error=str(error)))
                still_active[jobid]=(proc,log)
            finally:log.close()
        active=still_active;keep_lock=bool(cleanup_errors)
        if cleanup_errors:base.write(folder/'cleanup_failure.json',dict(errors=cleanup_errors,lock_retained=True))
        try:refresh('cleanup_failed' if keep_lock else 'interrupted')
        except Exception:pass  # Do not hide the original error if a saved case is corrupt.
        raise
    finally:
        if not keep_lock:lock.unlink()

def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory');parser.add_argument('--workers',type=int,required=True)
    args=parser.parse_args(argv)
    try:return run(args.directory,args.workers)
    except KeyboardInterrupt:return 130

if __name__=='__main__':raise SystemExit(cli())
