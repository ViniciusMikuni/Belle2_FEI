"""Ragged HDF5 layout, event consistency checks and streaming conversion."""
import gzip
import json
from itertools import zip_longest

import fixed
import h5py
import numpy as np

from physics import children_of, project_lcas


def fields(ints='', floats=''):
    return [(s, '<i4') for s in ints.split()] + [(s, '<f8') for s in floats.split()]


def vec(name):
    return ' '.join(f'{name}_{k}' for k in ('px', 'py', 'pz', 'E'))


MC = fields('mother pdg status primary side', 'mass') + fields('valid_vertex', vec('lab') +
    ' prod_x prod_y prod_z decay_x decay_y decay_z charge')
EVENT_VECS = ' '.join(vec(x) for x in ('beam_lab', 'visible_lab', 'missing_lab', 'beam_cm', 'visible_cm', 'missing_cm'))
SCHEMA = {
    'events': fields('experiment run event n_charged n_photons passes_grafei_multiplicity',
                     EVENT_VECS + ' missing_p_cm missing_m2 ' + vec('neutrinos_lab') + ' ' + vec('neutrinos_cm') +
                     ' inclusive_missing_E_cm inclusive_missing_m2 inclusive_missing_p_cm inclusive_visible_E_cm'),
    'generator': MC, 'truth': MC,
    'gen_to_truth': '<i4',
    'gen_b_sides': fields('mc_id hadronic descendant_neutrino'),
    'b_sides': fields('mc_id hadronic descendant_neutrino'),
    'leaf_map': fields('source source_id mc_id primary ancestor_b mass_class in_truth_lcas'),
    'particles': fields('source source_id pdg charge', vec('lab') +
                        ' pid_e pid_mu pid_pi pid_K pid_p dr dz x y z cluster_hits cluster_time cluster_e9e25'),
    'tracks': fields('id has_fit charge fit_abs_pdg', vec('lab') + ' d0 z0 fit_pvalue'),
    'clusters': fields('id hypotheses', 'raw_energy photon_energy theta phi radius time e9e21'),
    'track_cluster': fields('track_id cluster_id', 'weight'),
    'detector_mc': fields('source source_id mc_id', 'weight'),
    'fei_nodes': fields('parent pdg source source_id leaf_id mc_id', vec('lab')),
    'fei_candidates': fields('root rank mode', 'signal_probability mbc delta_e is_signal mc_errors'),
    'truth_leaf_ids': '<i4', 'truth_lcas': 'i1', 'reco_lcas': 'i1'
}
DETECTOR = {'tracks', 'clusters', 'track_cluster', 'detector_mc'}


def keys(mode):
    if mode not in ('particles', 'tracks_clusters'):
        raise ValueError(f'Unknown object level {mode}')
    return [k for k in SCHEMA if k not in (DETECTOR if mode == 'particles' else {'particles'})]


def typed(name, rows):
    dtype = np.dtype(SCHEMA[name])
    if dtype.names:
        rows = [tuple(x) for x in rows]
    return np.array(rows, dtype=dtype)


def truth_mapping(gen, truth):
    """Map generator ancestry to the mDST, including primaries transported by Geant4."""
    gen_children = children_of([row[0] for row in gen])
    truth_children = children_of([row[0] for row in truth])
    mapping = [-1] * len(gen)
    pending = [([i for i, row in enumerate(gen) if row[0] < 0],
                [i for i, row in enumerate(truth) if row[0] < 0])]
    while pending:
        gen_ids, truth_ids = pending.pop()
        for pdg, primary in {(gen[i][1], gen[i][3]) for i in gen_ids}:
            before = [i for i in gen_ids if (gen[i][1], gen[i][3]) == (pdg, primary)]
            after = [j for j in truth_ids if (truth[j][1], truth[j][3]) == (pdg, primary)]
            if len(before) != len(after):
                raise ValueError(f"Generator and mDST daughter counts differ for PDG {pdg}")
            # FullSim copies generator daughters in native order, then adds transport
            # secondaries. It can update the four-momentum, including for resonances.
            # Exact momenta also support external stores with reordered identical-PDG siblings.
            if len(before) > 1:
                matches = [[j for j in after if gen[i][7:11] == truth[j][7:11]] for i in before]
                if all(len(m) == 1 for m in matches) and len({m[0] for m in matches}) == len(after):
                    after = [m[0] for m in matches]
            for i, j in zip(before, after):
                mapping[i] = j
                daughters = gen_children[i]
                persisted = truth_children[j]
                # A transported particle can interact or leave the detector before its
                # EvtGen decay. Its generator daughters have no corresponding mDST rows.
                transport_ended = truth[j][2] & ((1 << 2) | (1 << 3))
                if daughters and transport_ended and not any(truth[k][3] for k in persisted):
                    continue
                if daughters:
                    pending.append((daughters, persisted))
    mapped = set(mapping)
    if any(row[3] and j not in mapped for j, row in enumerate(truth)):
        raise ValueError('Unmapped primary in the persisted MCParticle graph')
    return mapping


def check_record(r, job):
    event = r['events']
    if (event[:2] != [job['experiment'], job['run']] or
            not job['offset'] < event[2] <= job['offset'] + job['budget']):
        raise ValueError('Invalid event key')
    truth, leaves = r['truth'], r['leaf_map']
    mapping = truth_mapping(r['generator'], truth)
    if r['gen_to_truth'] != mapping:
        raise ValueError('Invalid generator-to-mDST map')
    if len(r['b_sides']) != 2 or len(r['gen_b_sides']) != 2:
        raise ValueError('Event does not contain two B sides')
    if {mapping[i[0]] for i in r['gen_b_sides']} != {i[0] for i in r['b_sides']}:
        raise ValueError('Inconsistent B-side mapping')
    if job['selection'] == 'double_hadronic' and not all(x[1] for x in r['gen_b_sides']):
        raise ValueError('Generated event failed the configured B selection')
    ids, matrix = r['truth_leaf_ids'], r['truth_lcas']
    if not all(0 <= i < len(truth) for i in ids):
        raise ValueError('Unknown LCAS truth leaf')
    m = np.asarray(matrix).reshape(len(ids), len(ids))
    if np.any((m < 0) | (m > 6)) or np.any(m != m.T) or np.any(m.diagonal()):
        raise ValueError('Invalid truth LCAS labels')
    if project_lcas(ids, matrix, [(x[2], x[3]) for x in leaves]) != r['reco_lcas']:
        raise ValueError('Incorrect reco-aligned LCAS')
    leaf_set = set(ids)
    if any(bool(x[6]) != (x[2] in leaf_set) for x in leaves):
        raise ValueError('Incorrect truth LCAS membership flag')
    sources = [tuple(x[:2]) for x in leaves]
    if len(set(sources)) != len(sources) or any(x[2] < -1 or x[2] >= len(truth) for x in leaves):
        raise ValueError('Invalid leaf references')
    if len(leaves) != sum(event[3:5]):
        raise ValueError('Reco multiplicity mismatch')
    if job['analysis']['object_level'] == 'particles':
        if sources != [tuple(x[:2]) for x in r['particles']]:
            raise ValueError('Particle-to-LCAS ordering mismatch')
        momenta = np.asarray([x[4:8] for x in r['particles']]).reshape(-1, 4)
        np.testing.assert_allclose(momenta.sum(axis=0), event[10:14], atol=1e-7)
    else:
        sizes = {1: len(r['tracks']), 2: len(r['clusters'])}
        for name in ('tracks', 'clusters'):
            if [x[0] for x in r[name]] != list(range(len(r[name]))):
                raise ValueError('Invalid detector source ordering')
        if any(not 0 <= k < sizes[t] for t, k in sources):
            raise ValueError('Invalid detector source reference')
        if any(not (0 <= t < sizes[1] and 0 <= c < sizes[2]) for t, c, _ in r['track_cluster']):
            raise ValueError('Invalid track-cluster relation')
        if any(not (0 <= k < sizes[t] and 0 <= m < len(truth)) for t,k,m,_ in r['detector_mc']):
            raise ValueError('Invalid detector-to-MC relation')
    for start in (6, 18):
        beam, vis, miss = np.array(event[start:start+12]).reshape(3, 4)
        np.testing.assert_allclose(beam - vis, miss, atol=1e-6)
    missing_cm = np.asarray(event[26:30])
    missing_p = np.linalg.norm(missing_cm[:3])
    np.testing.assert_allclose(event[30:32], [missing_p, missing_cm[3]**2-missing_p**2], atol=1e-6)
    nodes = r['fei_nodes']
    for i, node in enumerate(nodes):
        parent, _, kind, det, leaf, mc = node[:6]
        if not (-1 <= parent < i and -1 <= leaf < len(leaves) and -1 <= mc < len(truth)):
            raise ValueError('Invalid FEI node reference')
        if leaf >= 0 and (kind, det) != sources[leaf]:
            raise ValueError('FEI leaf uses a different detector source')
    if [x[0] for x in r['fei_candidates']] != [i for i,n in enumerate(nodes) if n[0] == -1]:
        raise ValueError('Invalid FEI roots')


def pack(destination, analysis_file, generator_file, job, provenance):
    names = keys(job['analysis']['object_level'])
    with h5py.File(destination, 'w') as h, gzip.open(analysis_file, 'rt') as reco, gzip.open(generator_file, 'rt') as gen:
        h.attrs['schema'] = 'belle2-decays-v2'
        h.attrs['job'] = json.dumps(job, sort_keys=True)
        h.attrs['provenance'] = json.dumps(provenance, sort_keys=True)
        ds, offsets = {}, {}
        for k in names:
            group = h if k == 'events' else h.create_group(k)
            ds[k] = group.create_dataset(k if k == 'events' else 'data', (0,), maxshape=(None,),
                                         dtype=np.dtype(SCHEMA[k]), compression='lzf')
            if k != 'events':
                offsets[k] = group.create_dataset('offsets', data=np.array([0], dtype='i8'), maxshape=(None,))
        caps = fixed.capacities(job["analysis"])
        dense = fixed.create(h,names,SCHEMA,job["target"],caps)
        count = 0
        for a,b in zip_longest(reco, gen):
            if a is None or b is None:
                raise ValueError('Generator and analysis streams have different lengths')
            r = json.loads(a)
            key, flags, g = json.loads(b)
            if key != r['events'][2]:
                raise ValueError('Event ID mismatch at generator join')
            r.update(generator=g, gen_b_sides=flags, gen_to_truth=truth_mapping(g, r['truth']))
            check_record(r, job)
            raw = {k:typed(k, [r[k]] if k == "events" else r[k]) for k in names}
            fixed.write(dense,count,raw,r["grafei"],caps)
            count += 1
            for k, data in raw.items():
                old = len(ds[k])
                ds[k].resize(old + len(data), axis=0)
                if len(data):
                    ds[k][old:] = data
                if k in offsets:
                    offsets[k].resize(count+1, axis=0)
                    offsets[k][count] = len(ds[k])
        if count != job['target'] or len(set(h['events']['event'])) != count:
            raise ValueError('Wrong accepted count or repeated event ID')
        h.attrs['complete'] = True


def inspect(path, job):
    names = keys(job['analysis']['object_level'])
    with h5py.File(path, 'r') as h:
        if not h.attrs.get('complete') or h.attrs['schema'] != 'belle2-decays-v2':
            raise ValueError(f'Incomplete shard {path}')
        stored = json.loads(h.attrs['job'])
        if any(stored[k] != job[k] for k in ('campaign', 'seed','sample','offset','budget','target','analysis')):
            raise ValueError(f'Wrong campaign or analysis settings in {path}')
        n = len(h['events'])
        if n != job['target'] or set(h.keys()) != set(names) | {'training'}:
            raise ValueError('HDF5 schema or event count mismatch')
        lengths = {}
        for key in names:
            if key != 'events':
                offsets = h[key]['offsets'][:]
                lengths[key] = np.diff(offsets)
                if len(offsets) != n+1 or offsets[0] or np.any(np.diff(offsets)<0) or offsets[-1] != len(h[key]['data']):
                    raise ValueError(f'Invalid offsets in {key}')
        evaluated = fixed.check(h["training"],lengths,fixed.capacities(job["analysis"]))
        ids = h['events']['event']
        if len(set(ids)) != n or np.any(ids <= job['offset']) or np.any(ids > job['offset']+job['budget']):
            raise ValueError('Invalid event IDs')
        return dict(events=n, grafei_evaluated=evaluated, fei_candidates=len(h['fei_candidates/data']),
                    fei_zero=int(np.sum(np.diff(h['fei_candidates/offsets'][:]) == 0)),
                    grafei_pass=int(sum(h['events']['passes_grafei_multiplicity'])), bytes=path.stat().st_size)
