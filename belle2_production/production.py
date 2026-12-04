#!/usr/bin/env python3
"""Independent CPU shards with immutable simulation checkpoints and replaceable analysis views."""
import argparse
import contextlib
import fcntl
import glob
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import yaml

from detector import verify_checkpoint

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / 'pilot.yaml'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def source_hash(names):
    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in names}


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.write('\n')
        temp = f.name
    os.replace(temp, path)


@contextlib.contextmanager
def lock(path):
    with path.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def load(path, simulation_only=False):
    with path.open() as f:
        c = yaml.safe_load(f)
    for v in (c['events_per_shard'], c['attempts_per_event'], *c['samples'].values(),
              *[c['slurm'][k] for k in ('nodes','tasks_per_node','cpus_per_task')]):
        if type(v) is not int or v <= 0:
            raise ValueError('Counts must be positive integers')
    if set(c['samples']) - {'charged','mixed'} or not c['samples']:
        raise ValueError('Samples must be charged or mixed')
    if not simulation_only:
        # Resolve the same explicit caps for every rank, view and last partial shard.
        from fixed import capacities
        c['analysis']['truncation'] = capacities(c['analysis'])
    if not simulation_only and c['analysis']['object_level'] not in ('particles','tracks_clusters'):
        raise ValueError('Unknown analysis object level')
    if c['selection'] not in ('double_hadronic','inclusive'):
        raise ValueError('Unknown B selection')
    c.setdefault('save_detector_response', False)
    if type(c['save_detector_response']) is not bool:
        raise ValueError('save_detector_response must be true or false')
    bg = c['background']
    if bg['mode'] not in ('mixing','overlay','none') or bool(bg['files']) != (bg['mode'] != 'none'):
        raise ValueError('Background mode and files disagree')
    files = []
    for pattern in bg['files']:
        p = Path(os.path.expandvars(pattern)).expanduser()
        found = sorted(glob.glob(str(p if p.is_absolute() else path.parent / p)))
        if not found or not all(Path(f).is_file() for f in found):
            raise ValueError(f'No readable background files for {pattern}')
        files.extend(str(Path(f).resolve()) for f in found)
    bg['files'] = sorted(set(files))
    return c


def tasks(c):
    offset = 0
    for sample in ('charged', 'mixed'):
        total = c['samples'].get(sample, 0)
        for shard, first in enumerate(range(0,total,c['events_per_shard'])):
            n = min(total-first, c['events_per_shard'])
            budget = n*c['attempts_per_event']
            if offset + budget >= 2**31:
                raise ValueError('Event range exceeds the supported event-number namespace')
            yield dict(campaign=c['campaign'], release=c['release'], experiment=c['experiment'], run=c['run'],
                       selection=c['selection'], background=c['background'], simulation_globaltags=c['simulation_globaltags'],
                       save_detector_response=c['save_detector_response'],
                       offset=offset, budget=budget, sample=sample, shard=shard, target=n,
                       seed=f"{c['campaign']}/{sample}/{shard}")
            offset += budget


def slurm_options(c, interactive):
    s = c['slurm']
    return ['--constraint=cpu', '-A', s['account'], '--nodes='+str(s['nodes']),
            '--ntasks-per-node='+str(s['tasks_per_node']), '--cpus-per-task='+str(s['cpus_per_task']),
            '--time='+s['time'], '--qos='+('interactive' if interactive else 'regular'),
            '--image='+s['image'], '--module=cvmfs', '-L', 'cvmfs']


def runtime(c):
    if c.get('local'):
        if os.getenv('BELLE2_RELEASE') != c['release'] or not shutil.which('basf2'):
            raise RuntimeError(f"Source b2setup for {c['release']} before using --local")
        return []
    return ['shifter', 'bash', str(ROOT/'bootstrap.sh'), c['release']]


def runtime_id(c):
    return 'native/' + c['release'] if c.get('local') else c['slurm']['image']


def run_logged(c, stage, work):
    with (work/'basf2.log').open('w') as log:
        flags = ['--stats'] if stage == 'simulate.py' else []
        args = runtime(c) + ['basf2','-p','0',*flags,str(ROOT/stage)]
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.getenv('PYTHONPATH',''),
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   BELLE2_PRODUCTION='1')
        print(f"{work}: {shlex.join(args)}", flush=True)
        started = time.monotonic()
        with subprocess.Popen(args, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        if proc.returncode:
            raise RuntimeError(f'{stage} failed ({proc.returncode}); see {work}/basf2.log')
        return dict(wall_seconds=time.monotonic()-started, cpu_seconds=usage.ru_utime + usage.ru_stime,
                    max_rss_mib=usage.ru_maxrss/1024)


def resolved_analysis(c, base):
    cfg = dict(c['analysis'])
    if cfg['globaltag'] == 'auto':
        # Resolve once for all nodes and retries, including alternate object levels.
        base.mkdir(parents=True, exist_ok=True)
        dest = base / ('analysis-tag-' + digest([c['campaign'],c['release'],runtime_id(c)]) + '.json')
        with lock(dest.with_suffix('.lock')):
            if not dest.exists():
                command = ('from modularAnalysis import getAnalysisGlobaltag; '
                           'import json; print("RESOLVED="+json.dumps(getAnalysisGlobaltag()))')
                output = subprocess.check_output(runtime(c) + ['python3','-c',command], text=True)
                values = [json.loads(s[9:]) for s in output.splitlines() if s.startswith('RESOLVED=')]
                if len(values) != 1 or not isinstance(values[0],str) or not values[0].strip():
                    raise RuntimeError('Could not resolve analysis globaltag; set analysis.globaltag in YAML')
                atomic_json(dest, values[0])
            cfg['globaltag'] = json.loads(dest.read_text())
    return cfg


def layout(c, jobs):
    image = runtime_id(c)
    raw = os.path.expandvars(c['output'])
    if '$' in raw:
        raise ValueError('Set PSCRATCH or choose an explicit output path in the configuration')
    work = Path(raw).expanduser().resolve()
    sim = digest([jobs, image, source_hash(['simulate.py','detector.py','physics.py','belle_objects.py','bootstrap.sh'])])
    return work / sim


def sim_stage(c, job, base):
    dest = base/'simulation'
    if dest.exists():
        report = json.loads((dest/'generation.json').read_text())
        verify_checkpoint(dest, job, report)
        return dest
    w = Path(tempfile.mkdtemp(prefix='simulation.partial-',dir=base))
    atomic_json(w/'job.json',job)
    duration = run_logged(c, 'simulate.py', w)
    report = json.loads((w/'generation.json').read_text())
    verify_checkpoint(w, job, report)
    atomic_json(w/'generation.json',dict(report, resources=duration, image=runtime_id(c)))
    w.rename(dest)
    return dest


def view_name(cfg):
    return cfg['object_level'] + '-' + digest([cfg,source_hash(['analyze.py','dataset.py','belle_objects.py','physics.py','grafei_reference.py','grafei_predict.py','fixed.py'])])


def produce(c, job, directory, cfg=None, *, simulation_only=False):
    base = directory/job['sample']/f"part-{job['shard']:05d}"
    base.mkdir(parents=True, exist_ok=True)
    with lock(base/'.lock'):
        sim = sim_stage(c, job, base)
        if simulation_only:
            return
        from dataset import pack, inspect
        if cfg is None:
            cfg = resolved_analysis(c,directory)
        dest = base/view_name(cfg)
        task = dict(job, mdst=str(sim/'mdst.root'), analysis=cfg)
        if dest.exists():
            inspect(dest/'events.h5',task)
            return
        w = Path(tempfile.mkdtemp(prefix='analysis.partial-',dir=base))
        atomic_json(w/'job.json',task)
        seconds = run_logged(c,'analyze.py',w)
        data = json.loads((w/'analysis_meta.json').read_text())
        data.update(simulation=json.loads((sim/'generation.json').read_text()), analysis_resources=seconds,
                    image=runtime_id(c))
        pack(w/'events.h5',w/'analysis.jsonl.gz',sim/'generator.jsonl.gz',task,data)
        report = inspect(w/'events.h5',task)
        atomic_json(w/'summary.json',dict(report, **data))
        (w/'analysis.jsonl.gz').unlink()
        w.rename(dest)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','allocate','submit','check','run','worker','validate'])
    parser.add_argument('config',type=Path,nargs='?',default=DEFAULT)
    parser.add_argument('--smoke', action='store_true', help='Use one accepted event per configured sample in a distinct campaign')
    parser.add_argument('--simulation-only', action='store_true',
                        help='Run and verify Geant4, digitization and reconstruction through mDST')
    parser.add_argument('--local', action='store_true',
                        help='Use a locally installed Belle II release for run, check or validate')
    a = parser.parse_args()
    if a.local and a.action not in ('run', 'check', 'validate'):
        parser.error('--local is supported with run, check or validate')
    path = a.config.resolve()
    c = load(path, simulation_only=a.simulation_only)
    c['local'] = a.local
    if a.smoke:
        c['campaign'] += '-smoke'
        c['samples'] = {name: 1 for name in c['samples']}
    suffix = ['--smoke'] if a.smoke else []
    if a.simulation_only:
        suffix.append('--simulation-only')
    jobs = list(tasks(c))
    if a.action == 'plan':
        print(json.dumps(jobs, indent=2))
        return
    if a.action == 'allocate':
        print(shlex.join(['salloc',*slurm_options(c,True)]))
        return
    entry = [sys.executable, str(ROOT/'production.py')]
    if a.action == 'submit':
        payload = shlex.join(entry + ['run',str(path),*suffix])
        subprocess.run(['sbatch',*slurm_options(c,False),'--job-name=belle2-bb','--wrap',payload],check=True)
        return
    if not a.local and not os.getenv('SLURM_JOB_ID') and a.action not in ('validate',):
        raise RuntimeError('Allocation required. Use submit, or the salloc command printed by allocate.')
    if a.action == 'check':
        if not a.simulation_only:
            import dataset  # verify host-side h5py and numpy before launching analysis
        launch = [] if a.local else ['srun','--nodes='+os.environ.get('SLURM_JOB_NUM_NODES','1'),
                                     '--ntasks-per-node=1','--ntasks='+os.environ.get('SLURM_JOB_NUM_NODES','1')]
        subprocess.run([*launch,*runtime(c),
                        'python3',str(ROOT/'runtime_check.py'),*(['--simulation-only'] if a.simulation_only else [])],check=True)
        return
    started = time.monotonic()
    if a.action == 'run' and not a.local:
        subprocess.run(['srun','--ntasks='+os.environ['SLURM_NTASKS'],'--cpu-bind=cores','--kill-on-bad-exit=0',
                        *entry,'worker',str(path),*suffix],check=True)
    directory = layout(c,jobs)
    if a.action == 'worker' or (a.local and a.action == 'run'):
        rank, world = (0, 1) if a.local else (int(os.environ['SLURM_PROCID']), int(os.environ['SLURM_NTASKS']))
        failures = []
        for job in jobs[rank::world]:
            try:
                produce(c,job,directory,simulation_only=a.simulation_only)
            except Exception:
                failures.append(job['seed'])
                traceback.print_exc()
        if failures:
            raise RuntimeError(f'Failed shards: {failures}')
        if a.action == 'worker':
            return
    summaries = {}
    if a.simulation_only:
        summary_name = 'detector'
        for j in jobs:
            dest = directory/j['sample']/f"part-{j['shard']:05d}"/'simulation'
            report = json.loads((dest/'generation.json').read_text())
            verify_checkpoint(dest, j, report)
            summaries[j['seed']] = dict(report['detector'], directory=str(dest))
    else:
        from dataset import inspect
        cfg = resolved_analysis(c,directory)
        summary_name = view_name(cfg)
        for j in jobs:
            dest = directory/j['sample']/f"part-{j['shard']:05d}"/summary_name
            summaries[j['seed']] = inspect(dest/'events.h5', dict(j, analysis=cfg))
    result = dict(shards=summaries,events=sum(s['events'] for s in summaries.values()))
    result['accepted_by_sample'] = {s: sum(summaries[j['seed']]['events'] for j in jobs if j['sample']==s)
                                    for s in c['samples']}
    if a.action == 'run':
        result['launcher_wall_seconds'] = time.monotonic()-started
    if a.action == 'run' and not a.local:
        result['allocated_nodes'] = int(os.environ.get('SLURM_JOB_NUM_NODES','1'))
    atomic_json(directory/(summary_name+'-summary.json'),result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    cli()
