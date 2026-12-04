#!/usr/bin/env python3
"""Generate forced D l nu signal and importance-sampled BB backgrounds from one campaign card.

total_events and events_per_shard count EvtGen trials before any filter.
mixture divides the total between forced signal, neutral background and charged background.
The output contains mDSTs for retained events and an accounting of every trial.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import glob
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import uuid

import numpy as np

SCRIPT = Path(__file__).resolve()
BASE = SCRIPT.parent
RELEASE = 'release-11-00-00'
SCHEMA = 'belle2-joint-dlnu-1'
TRIAL = np.dtype([('event', '<i4'), ('n_true', 'i1'), ('priority', '?'),
                  ('kept', '?'), ('probability', '<f8')])
SOURCE_NAMES = ('signal', 'background_mixed', 'background_charged')


def primary_children(p):
    # Ignore only explicitly flagged radiative photons, not arbitrary real photons.
    return [d for d in p.getDaughters() if d.isPrimaryParticle()
            and not (d.getPDG()==22 and int(d.getStatus()) & ((1<<7)|(1<<8)))]


def truth_signal(mc, source):
    ups = [p for p in mc if p.getPDG()==300553 and
           sum(abs(d.getPDG()) in (511,521) for d in primary_children(p))==2]
    if len(ups)!=1:
        raise ValueError('Missing unique generated Upsilon -> BB')
    roots = [p for p in primary_children(ups[0]) if abs(p.getPDG()) in (511,521)]
    matches = set()
    for root in roots:
        species = 521 if source==2 else 511
        if abs(root.getPDG())!=species:
            raise ValueError('Generator BB species disagrees with input manifest')
        if species!=511:
            continue
        b = root
        children = primary_children(b)
        b_ids = [int(b.getArrayIndex())]
        while len(children)==1 and abs(children[0].getPDG())==511:
            b = children[0]
            b_ids.append(int(b.getArrayIndex()))
            children = primary_children(b)
        sign = 1 if b.getPDG()==511 else -1
        codes = sorted(sign*d.getPDG() for d in children)
        if codes not in ([-411,-11,12],[-411,-13,14]):
            continue
        charm = next(p for p in children if abs(p.getPDG())==411)
        if sorted(sign*d.getPDG() for d in primary_children(charm))==[-211,-211,321]:
            matches.add(tuple(b_ids))
    if source==0 and not matches:
        raise ValueError('Forced mDST contains an event without the requested generated decay')
    return ups[0], matches


def campaign_counts(cfg):
    """Apportion an exact trial budget using integer ratios and largest remainders."""
    names = SOURCE_NAMES
    total, mixture = cfg['total_events'], cfg['mixture']
    if type(total) is not int or total < len(names):
        raise ValueError('total_events must be an integer of at least 3')
    if (not isinstance(mixture, dict) or set(mixture) != set(names)
            or any(type(v) is not int or v <= 0 for v in mixture.values())):
        raise ValueError(f'mixture requires positive integer weights for {names}')
    scale = sum(mixture.values())
    sizes = {name: total * mixture[name] // scale for name in names}
    remainders = sorted(names, key=lambda name: -(total * mixture[name] % scale))
    for name in remainders[:total - sum(sizes.values())]:
        sizes[name] += 1
    # Even a three-event pilot exercises all three sources.
    for name in names:
        if sizes[name] == 0:
            donor = max((k for k in names if sizes[k] > 1),
                        key=lambda k: sizes[k] * scale - total * mixture[k])
            sizes[donor] -= 1
            sizes[name] = 1
    return sizes


def priority(rows):
    """K+ pi- pi- l+ or its conjugate among primary final particles, from either B."""
    parents = {r[0] for r in rows if r[3] and r[0] >= 0}
    # mc_snapshot assigns side -1 to beam particles and 0/1 to the two B trees.
    count = Counter(r[1] for i, r in enumerate(rows) if r[3] and r[4] >= 0 and i not in parents)
    return any(count[sign*321] and count[-sign*211] >= 2
               and (count[-sign*11] or count[-sign*13]) for sign in (1, -1))


def sample_trial(seed, event, promising, first, control_probability):
    # One unconditionally simulated event per shard also makes single-event smoke runs valid.
    probability = 1.0 if first or promising else control_probability
    bits = hashlib.sha256(f'dlnu-control-v1/{seed}/{event}'.encode()).digest()[:8]
    keep = int.from_bytes(bits, 'big') < int(probability * 2**64)
    return keep, probability


def simulate():
    import basf2 as b2
    from ROOT import Belle2, TFile
    from generators import add_evtgen_generator
    from mdst import add_mdst_output
    from reconstruction import add_reconstruction
    from belle_objects import mc_snapshot
    from detector import add_full_detector, add_response_output, complete_report

    job = json.loads(Path('job.json').read_text())
    n = job['target']
    source = job['source']
    forced = source == 0
    control_probability = job['control_keep_probability']
    allowed_pairs = {tuple(sorted(pair)) for pair in job['allowed_pairs']}
    b2.set_random_seed(job['seed'])
    for tag in reversed(job['simulation_globaltags']):
        b2.conditions.prepend_globaltag(tag)

    class Sample(b2.Module):
        def initialize(self):
            self.trials = []
            self.truth = gzip.open('generator.jsonl.gz', 'wt')

        def event(self):
            mc, _, flags, rows = mc_snapshot(job['sample'])
            ups, signal_bs = truth_signal(mc, source)
            if forced:
                pair = tuple(sorted(p.getPDG() for p in primary_children(ups) if abs(p.getPDG()) == 511))
                if pair not in allowed_pairs:
                    raise ValueError(f'Unexpected neutral B pair in the forced sample: {pair}')
            meta = Belle2.PyStoreObj('EventMetaData')
            event = int(meta.getEvent())
            high = not forced and priority(rows)
            keep, prob = sample_trial(job['seed'], event, high, not self.trials, control_probability)
            self.trials.append((event, len(signal_bs), high, keep, prob))
            if keep:
                self.truth.write(json.dumps([event, flags, rows]) + '\n')
            self.return_value(int(keep))

        def terminate(self):
            self.truth.close()

    main = b2.create_path()
    main.add_module('EventInfoSetter', expList=[job['experiment']], runList=[job['run']],
                    evtNumList=[job['offset']+n], skipNEvents=job['offset'])
    if forced:
        card = Path('signal.dec').resolve()
        card.write_text(job['evtgen_decay'])
        add_evtgen_generator(main, finalstate='signal', signaldecfile=str(card), coherentMixing=True)
    else:
        add_evtgen_generator(main, finalstate=job['sample'], coherentMixing=True)
    sample = Sample()
    main.add_module(sample).if_value('=0', b2.create_path(), b2.AfterConditionPath.END)
    modules = add_full_detector(main, job['background'])
    response = add_response_output(main, job['save_detector_response'], n)
    add_reconstruction(main)
    add_mdst_output(main, mc=True, filename='mdst.root')
    b2.process(main)

    trials = np.array(sample.trials, dtype=TRIAL)
    if len(trials) != n:
        raise ValueError(f'Generated {len(trials)} of {n} requested trials')
    kept = trials['kept']
    n_kept = int(kept.sum())
    detector_keys = {(job['experiment'], job['run'], int(i)) for i in trials['event'][kept]}
    if set(response.counts) != detector_keys:
        raise ValueError('Detector event identities disagree with the sampling decisions')
    audit = complete_report(modules, response, dict(job, target=n_kept))
    np.save('sampling.npy', trials, allow_pickle=False)
    report = dict(run_id=job['run_id'], seed=job['seed'], generated=n, accepted=n_kept,
                  tags=list(map(str, b2.conditions.globaltags)), detector=audit,
                  sampling_sha256=hashlib.sha256(Path('sampling.npy').read_bytes()).hexdigest())
    mdst = TFile.Open('mdst.root')
    if not mdst or mdst.IsZombie():
        raise ValueError('Unreadable enriched mDST')
    try:
        tree = mdst.Get('tree')
        persistent = mdst.Get('persistent')
        if (not tree or tree.GetEntries() != n_kept or not tree.GetBranch('MCParticles')
                or not persistent or persistent.GetEntry(0) <= 0):
            raise ValueError('Incomplete enriched mDST or missing generator truth')
        report.update(mdst_globaltags=str(persistent.FileMetaData.getDatabaseGlobalTag()),
                      mdst_release=str(persistent.FileMetaData.getRelease()))
    finally:
        mdst.Close()
    Path('generation.json').write_text(json.dumps(report))
    print(b2.statistics)


def read_card(path):
    import yaml
    cfg = yaml.safe_load(path.read_text())
    if cfg['release'] != RELEASE or cfg['selection'] != 'inclusive' or cfg['attempts_per_event'] != 1:
        raise ValueError(f'This production uses {RELEASE}, inclusive generation and one trial per event')
    campaign_counts(cfg)
    if (type(cfg['events_per_shard']) is not int or cfg['events_per_shard'] < 1
            or cfg['total_events'] >= 2**31):
        raise ValueError('Require positive integer shard size and fewer than 2**31 generated trials')
    probability = cfg['control_keep_probability']
    if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError('control_keep_probability must be in (0, 1]')
    if not cfg['evtgen_decay'].strip().endswith('End') or set(cfg['verify_decays']) != {300553}:
        raise ValueError('Supply the full signal decay card and the allowed Upsilon(4S) daughter pairs')
    def resolve(value):
        raw = os.path.expandvars(value)
        if '$' in raw:
            raise ValueError(f'Unresolved variable in {value}')
        return path.parent / Path(raw).expanduser()
    for name in ('output', 'processed_output'):
        cfg[name] = str(resolve(cfg[name]).resolve())
    bg = cfg['background']
    if bg['mode'] not in ('none', 'overlay', 'mixing') or bool(bg['files']) != (bg['mode'] != 'none'):
        raise ValueError('Beam-background mode and files disagree')
    files = []
    for pattern in bg['files']:
        matches = sorted(glob.glob(str(resolve(pattern))))
        if not matches or any(not Path(f).is_file() for f in matches):
            raise ValueError(f'No readable beam-background files for {pattern}')
        files.extend(matches)
    bg['files'] = sorted(set(files))
    return cfg


def settings_digest(cfg):
    settings = {k:v for k,v in cfg.items() if k not in ('slurm', 'output', 'processed_output')}
    settings['image'] = cfg['slurm']['image']
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def steering_digest():
    digest = hashlib.sha256()
    for name in (SCRIPT.name, 'detector.py', 'physics.py', 'belle_objects.py', 'bootstrap.sh'):
        digest.update((BASE/name).read_bytes())
    return digest.hexdigest()


def shard_jobs(cfg, run_id):
    counts = campaign_counts(cfg)
    offset = 0
    for source, name in enumerate(SOURCE_NAMES):
        for shard, first in enumerate(range(0, counts[name], cfg['events_per_shard'])):
            size = min(cfg['events_per_shard'], counts[name] - first)
            yield dict(run_id=run_id, campaign=cfg['campaign'], source=source,
                       sample='charged' if source == 2 else 'mixed', shard=shard,
                       experiment=cfg['experiment'], run=cfg['run'], offset=offset, target=size,
                       seed=f"{cfg['campaign']}/{run_id}/{name}/{shard}",
                       background=cfg['background'], simulation_globaltags=cfg['simulation_globaltags'],
                       save_detector_response=cfg['save_detector_response'],
                       control_keep_probability=1.0 if source == 0 else cfg['control_keep_probability'],
                       evtgen_decay=cfg['evtgen_decay'] if source == 0 else None,
                       allowed_pairs=cfg['verify_decays'][300553] if source == 0 else [])
            offset += size


def shard_directory(cfg, job):
    return Path(cfg['output'])/SOURCE_NAMES[job['source']]/f"part-{job['shard']:05d}"/'simulation'


def manifest_for(cfg, state):
    path = Path(cfg['output'])/'dlnu-run.json'
    if not path.is_file():
        raise ValueError(f'{path}: missing joint-generation manifest')
    manifest = json.loads(path.read_text())
    if (manifest['schema'] != SCHEMA or manifest['settings'] != settings_digest(cfg)
            or manifest['state'] != state):
        raise ValueError(f'{path}: expected the {state} production for this card')
    return manifest


def write_manifest(path, manifest):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        json.dump(manifest, tmp, indent=2)
    os.replace(tmp.name, path)


@contextmanager
def exclusive(path):
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_shard(directory, job):
    from detector import verify_checkpoint
    if json.loads((directory/'job.json').read_text()) != job:
        raise ValueError(f'{directory}: shard belongs to a different generation')
    report = json.loads((directory/'generation.json').read_text())
    if (report['run_id'] != job['run_id'] or report['seed'] != job['seed']
            or report['generated'] != job['target']):
        raise ValueError(f'{directory}: inconsistent generator provenance or exposure')
    path = directory/'sampling.npy'
    if hashlib.sha256(path.read_bytes()).hexdigest() != report['sampling_sha256']:
        raise ValueError(f'{path}: generator accounting checksum mismatch')
    trials = np.load(path, allow_pickle=False)
    if trials.dtype != TRIAL or trials.shape != (job['target'],):
        raise ValueError(f'{path}: invalid trial ledger shape or type')
    expected = np.where(trials['priority'], 1.0, job['control_keep_probability'])
    expected[0] = 1.0
    ntrue = trials['n_true']
    if (not np.array_equal(trials['event'], np.arange(job['offset']+1, job['offset']+1+job['target']))
            or not np.array_equal(trials['probability'], expected)
            or np.any(~trials['kept'] & (expected == 1))
            or trials['kept'].sum() != report['accepted'] or np.any((ntrue < 0) | (ntrue > 2))
            or (job['source'] == 0 and (np.any(ntrue == 0) or trials['priority'].any()))
            or (job['source'] == 2 and np.any(ntrue))):
        raise ValueError(f'{path}: trial identities, selection or truth counts disagree')
    verify_checkpoint(directory, dict(job, target=report['accepted']), report)
    return trials


def worker(cfg, manifest, local, rank, world, resume):
    from itertools import islice
    prefix = [] if local else ['shifter', 'bash', str(BASE/'bootstrap.sh'), RELEASE]
    command = [*prefix, 'basf2', '-p', '0', '--stats', str(SCRIPT)]
    env = dict(os.environ, DLNU_SIMULATE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONPATH=str(BASE)+os.pathsep+os.getenv('PYTHONPATH',''))
    for job in islice(shard_jobs(cfg, manifest['run_id']), rank, None, world):
        dest = shard_directory(cfg, job)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with exclusive(dest.parent/'.lock'):
            if resume and dest.is_dir():
                check_shard(dest, job)
                continue
            if dest.exists():
                raise FileExistsError(dest)
            stage = Path(tempfile.mkdtemp(prefix='simulation.partial-', dir=dest.parent))
            (stage/'job.json').write_text(json.dumps(job))
            print(f"{job['seed']} -> {stage}", flush=True)
            with (stage/'basf2.log').open('w') as log:
                proc = subprocess.run(command, cwd=stage, env=env, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(f"basf2 exited {proc.returncode}; see {stage/'basf2.log'}")
            check_shard(stage, job)
            stage.rename(dest)


def run(cfg, card, local, resume):
    root = Path(cfg['output'])
    root.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(root.parent/('.'+root.name+'.generation.lock')):
        if resume:
            manifest = manifest_for(cfg, 'incomplete')
            if manifest['steering'] != steering_digest() or manifest['local'] != local:
                raise ValueError('The interrupted campaign used different generation code or runtime')
        else:
            if root.exists() and (not root.is_dir() or any(root.iterdir())):
                raise FileExistsError(f'Fresh generation requires an empty output directory: {root}')
            root.mkdir(exist_ok=True)
            manifest = dict(schema=SCHEMA, campaign=cfg['campaign'], run_id=uuid.uuid4().hex,
                            state='incomplete', settings=settings_digest(cfg),
                            steering=steering_digest(), local=local)
            write_manifest(root/'dlnu-run.json', manifest)
        if local:
            worker(cfg, manifest, True, 0, 1, resume)
        else:
            env = dict(os.environ, DLNU_WORKER=manifest['run_id'])
            subprocess.run(['srun', '--ntasks='+os.environ['SLURM_NTASKS'], '--cpu-bind=cores',
                            sys.executable, str(SCRIPT), 'resume' if resume else 'run', str(card)],
                           env=env, check=True)
        totals = dict.fromkeys(SOURCE_NAMES, 0)
        for job in shard_jobs(cfg, manifest['run_id']):
            trials = check_shard(shard_directory(cfg, job), job)
            totals[SOURCE_NAMES[job['source']]] += int(trials['kept'].sum())
        manifest.update(state='complete', generated=campaign_counts(cfg), simulated=totals)
        write_manifest(root/'dlnu-run.json', manifest)
        print(json.dumps(dict(generated=manifest['generated'], simulated=totals), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('allocate','submit','plan','run','resume','validate'))
    parser.add_argument('recipe', type=Path)
    parser.add_argument('--local', action='store_true', help='run in a configured basf2 release')
    args = parser.parse_args()
    card = args.recipe.resolve()
    cfg = read_card(card)
    if args.action in ('allocate','submit'):
        s = cfg['slurm']
        options = ['-A', s['account'], '-C', 'cpu', '-N', str(s['nodes']),
                   '--ntasks-per-node='+str(s['tasks_per_node']), '--cpus-per-task='+str(s['cpus_per_task']),
                   '-t', s['time'], '--image='+s['image'], '--module=cvmfs']
        if args.action == 'allocate':
            print(shlex.join(['salloc', '-q', 'interactive', *options]))
        else:
            command = shlex.join([sys.executable, str(SCRIPT), 'run', str(card)])
            subprocess.run(['sbatch', '-q', 'regular', *options, '--job-name=dlnu', '--wrap', command], check=True)
    elif args.action == 'plan':
        print(json.dumps(campaign_counts(cfg), indent=2))
    elif args.action == 'validate':
        manifest = manifest_for(cfg, 'complete')
        for job in shard_jobs(cfg, manifest['run_id']):
            check_shard(shard_directory(cfg, job), job)
        print('Verified all generated shards.')
    elif os.getenv('DLNU_WORKER'):
        manifest = manifest_for(cfg, 'incomplete')
        if os.environ['DLNU_WORKER'] != manifest['run_id'] or steering_digest() != manifest['steering']:
            raise ValueError('Slurm worker and launcher have different generation identities or code')
        worker(cfg, manifest, False, int(os.environ['SLURM_PROCID']), int(os.environ['SLURM_NTASKS']),
               args.action == 'resume')
    else:
        if args.local and os.getenv('BELLE2_RELEASE') != RELEASE:
            parser.error(f'--local requires {RELEASE}')
        if not args.local and not os.getenv('SLURM_NTASKS'):
            parser.error('Start a CPU allocation or use submit')
        run(cfg, card, args.local, args.action == 'resume')


if __name__ == '__main__':
    if os.environ.get('DLNU_SIMULATE'):
        simulate()
    else:
        main()


