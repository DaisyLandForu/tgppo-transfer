"""Observe an unchanged CPU evaluation subprocess; no torch, threads or solves here."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

PACKAGE = Path(__file__).resolve().parent
ORIGINAL = PACKAGE.with_name('paper500-test66-20261123')/'custom_job.sh'
ROOT = PACKAGE.parents[2]
RUN = ROOT/'tgppo/runs/paper500-test66-20261123'


def number(root, names):
    for name in names:
        try:
            value=(root/name).read_text().strip()
            return None if value=='max' else int(value)
        except (OSError,ValueError):
            pass
    return None


def memory_sample(root=Path('/sys/fs/cgroup')):
    events={}
    for name in ('memory.events','memory/memory.oom_control'):
        try:
            events={k:int(v) for k,v in (line.split() for line in (root/name).read_text().splitlines())}
            break
        except (OSError,ValueError):
            pass
    return dict(current_bytes=number(root,['memory.current','memory/memory.usage_in_bytes']),
        peak_bytes=number(root,['memory.peak','memory/memory.max_usage_in_bytes']),
        limit_bytes=number(root,['memory.max','memory/memory.limit_in_bytes']),events=events)


def processes(pid):
    result=[]
    pending=[pid]
    seen=set()
    while pending:
        current=pending.pop()
        if current in seen:continue
        seen.add(current)
        root=Path('/proc')/str(current)
        try:
            fields=dict(line.split(':',1) for line in (root/'status').read_text().splitlines() if ':' in line)
            result.append(dict(pid=current,name=fields.get('Name','').strip(),
                rss_kib=int(fields.get('VmRSS','0 kB').split()[0]),
                virtual_kib=int(fields.get('VmSize','0 kB').split()[0])))
            pending.extend(int(p) for p in (root/'task'/str(current)/'children').read_text().split())
        except (OSError,ValueError):
            pass
    return result


def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def supervise(command, path, interval=15):
    state=dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        command=command,supervisor_pid=os.getpid(),host=__import__('socket').gethostname(),
        training_steps=0,gpu=False,samples=0,observed_peak_bytes=0,
        note='Memory/exit observation only. A whole-container SIGKILL can prevent final logging; no platform-cause inference.')
    write(path,state)
    child=subprocess.Popen(command,start_new_session=True)
    state['child_pid']=child.pid
    signal_history=[]
    old={}
    def publish():
        try:write(path,state)
        except OSError as exc:
            print('Monitor write failed; evaluation continues: '+repr(exc),file=sys.stderr,flush=True)
    def forward(signum,frame):
        signal_history.append(dict(signal=signum,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        state['signals']=signal_history
        publish()
        try:os.killpg(child.pid,signum)
        except ProcessLookupError:pass
    for sig in (signal.SIGTERM,signal.SIGINT):old[sig]=signal.signal(sig,forward)
    next_sample=0
    try:
        while True:
            code=child.poll()
            if time.monotonic()>=next_sample or code is not None:
                sample=memory_sample()
                if not state['samples']:state['initial_events']=sample['events']
                state.update(samples=state['samples']+1,last_sample_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    latest_memory=sample,processes=processes(child.pid),returncode=code,signals=signal_history)
                state['oom_kill_delta']=sample['events'].get('oom_kill',0)-state['initial_events'].get('oom_kill',0)
                state['observed_peak_bytes']=max([state['observed_peak_bytes']]+[
                    v for v in (sample['current_bytes'],sample['peak_bytes']) if v is not None])
                if code is not None:state['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
                publish()
                next_sample=time.monotonic()+interval
            if code is not None:
                print(json.dumps(dict(evaluation_exit_code=code,monitor=str(path),oom_kill_delta=state['oom_kill_delta']),ensure_ascii=False),flush=True)
                return code if code>=0 else 128-code
            time.sleep(.25)
    finally:
        if child.poll() is None:
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                child.wait(timeout=5)
        for sig,handler in old.items():signal.signal(sig,handler)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','status','summarize'))
    parser.add_argument('--shard',type=int,choices=range(3))
    parser.add_argument('--workers',type=int,choices=(4,8),default=4)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    command=['bash',str(ORIGINAL),args.command]
    if args.command!='run':os.execvp('bash',command)
    if args.shard is None:parser.error('run requires --shard 0..2')
    command+=['--shard',str(args.shard),'--workers',str(args.workers),'--resume']
    folder=RUN/'recovery-monitor'
    folder.mkdir(parents=True,exist_ok=True)
    name='shard{}-{}-{}.json'.format(args.shard,datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'),uuid.uuid4().hex[:8])
    path=folder/name
    print('CPU evaluation recovery monitor: '+str(path),flush=True)
    sys.exit(supervise(command,path))


if __name__=='__main__':main()
