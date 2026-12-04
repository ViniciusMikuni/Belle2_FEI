"""Campaign-wide dense training tensors and graph-reference handling."""
import json

import numpy as np

CAPS = dict(leaves=64, generator=256, truth=512, tracks=64, clusters=128,
            track_cluster=256, detector_mc=512, fei_candidates=128, fei_nodes=2048)
AXIS = dict(particles='leaves', leaf_map='leaves', truth_leaf_ids='leaves',
            gen_to_truth='generator', b_sides='two', gen_b_sides='two')
MATRICES = dict(truth_lcas='truth_leaf_ids', reco_lcas='leaf_map')
PRED = {'grafei_lcas': ('i1', 2, -2), 'grafei_mass': ('i1', 1, -2), 'grafei_sig_side': ('i1', 1, -2),
        'grafei_edge_prob': ('f4', 2, np.nan), 'grafei_mass_prob': ('f4', 1, np.nan)}
SUMMARY_FIELDS = ['probEdgeProd','probEdgeGeom','probEdgeMean','validTree','goodEvent','nFSP',
                  'nPredictedUnmatched','nPredictedUnmatched_noPhotons'] + [
                      'n'+particle+'_'+stage for stage in ('preFit','postFit')
                      for particle in ('Charged','Electrons','Muons','Pions','Kaons','Protons','Photons','Others','Leptons')]
SUMMARY_DTYPE = np.dtype([('status','i1')]+[(k,'f4') for k in SUMMARY_FIELDS])
REFERENCES = {'generator': [('mother','generator')], 'truth': [('mother','truth')],
              'gen_b_sides':[('mc_id','generator')], 'b_sides':[('mc_id','truth')],
              'leaf_map':[('mc_id','truth'),('ancestor_b','truth')],
              'fei_nodes':[('parent','fei_nodes'),('leaf_id','leaf_map'),('mc_id','truth')]}


def capacities(cfg):
    custom = cfg.get('truncation', {})
    if not isinstance(custom, dict) or set(custom)-set(CAPS):
        raise ValueError('Invalid analysis.truncation keys')
    caps = dict(CAPS, **custom)
    if any(type(v) is not int or v <= 0 for v in caps.values()):
        raise ValueError('Truncation capacities must be positive integers')
    return caps


def table_caps(names, caps):
    widths = dict(caps, two=2)
    return {k:widths[AXIS.get(k,k)] for k in names if k not in ('events', *MATRICES)}


def create(h, names, schema, n, caps):
    g = h.create_group('training')
    g.attrs['capacities'] = json.dumps(caps, sort_keys=True)
    masks = g.create_group('mask')
    widths = table_caps(names,caps)
    g.create_dataset('counts',(n,),dtype=[(k,'i4') for k in widths])
    def tensor(name, shape, dtype, fill=None):
        g.create_dataset(name,(n,*shape),dtype=dtype,chunks=(1,*shape),compression='lzf',fillvalue=fill)
    for k, width in widths.items():
        tensor(k,(width,),np.dtype(schema[k]))
        masks.create_dataset(k,(n,width),dtype='?',compression='lzf')
    size = caps['leaves']
    for k in MATRICES:
        tensor(k,(size,size),'i1',-2)
    for k,(dtype,axes,fill) in PRED.items():
        tail = (7,) if k.endswith('_prob') else ()
        tensor(k,(size,)*axes+tail,dtype,fill)
    g.create_dataset('grafei_event',(n,),dtype=SUMMARY_DTYPE)
    g['events'] = h['events']
    return g


def retained_indices(raw,widths):
    ids = {k:np.arange(min(len(raw[k]),v)) for k,v in widths.items()}
    # Keep complete trees, including all daughters of each retained FEI candidate.
    starts = raw['fei_candidates']['root']
    ends = np.append(starts[1:],len(raw['fei_nodes'])) if len(starts) else np.array([],dtype=int)
    n = min(len(ids['fei_candidates']),int(np.count_nonzero(ends <= widths['fei_nodes'])))
    ids['fei_candidates'] = np.arange(n)
    ids['fei_nodes'] = np.arange(ends[n-1] if n else 0)
    if 'tracks' in widths:
        for k in ('track_cluster','detector_mc'):
            rows = raw[k]
            if k == 'track_cluster':
                valid = (rows['track_id']<widths['tracks']) & (rows['cluster_id']<widths['clusters'])
            else:
                bound = np.where(rows['source']==1,widths['tracks'],widths['clusters'])
                valid = (rows['source_id']<bound) & (rows['mc_id']<widths['truth'])
            ids[k] = np.flatnonzero(valid)[:widths[k]]
    return ids


def write(g,i,raw,pred,caps):
    widths = table_caps(raw,caps)
    ids = retained_indices(raw,widths)
    g['counts'][i] = tuple(len(raw[k]) for k in g['counts'].dtype.names)
    for k, indices in ids.items():
        values = raw[k][indices].copy()
        if k in ('gen_to_truth','truth_leaf_ids'):
            values[values>=widths['truth']] = -1
        for field, target in REFERENCES.get(k,()):
            values[field][values[field]>=len(ids[target])] = -1
        # IDs of sources absent from the dense detector tensors are explicitly unmapped.
        if k in ('leaf_map','fei_nodes') and 'tracks' in widths:
            for kind,target in ((1,'tracks'),(2,'clusters')):
                values['source_id'][(values['source']==kind)&(values['source_id']>=len(ids[target]))] = -1
        if len(values):
            g[k][i,:len(values)] = values
            g['mask'][k][i,:len(values)] = True
    for name,axis in MATRICES.items():
        n = len(raw[axis])
        size = len(ids[axis])
        if size:
            g[name][i,:size,:size] = raw[name].reshape(n,n)[:size,:size]
    save_prediction(g,i,pred,len(raw['leaf_map']),len(ids['leaf_map']),raw['events'][0])


def save_prediction(g,i,pred,n,keep,event):
    status = pred['status']
    expected = 0 if n < 2 else (1 if event['passes_grafei_multiplicity'] else 2)
    if status != expected:
        raise ValueError('Missing or inconsistent graFEI inference status')
    scores = pred.get('extra',{})
    g['grafei_event'][i] = tuple([status]+[scores['graFEI_'+k] if status==1 else np.nan for k in SUMMARY_FIELDS])
    if status != 1:
        return
    node, edge = np.asarray(pred['node']),np.asarray(pred['edge'])
    if node.shape != (n,7) or edge.shape != (n,n,7):
        raise ValueError('Wrong graFEI probability tensor shape')
    pairs = ~np.eye(n,dtype=bool)
    for probs in (node, edge[pairs]):
        if not np.isfinite(probs).all() or (probs<0).any():
            raise ValueError('Invalid graFEI probabilities')
        np.testing.assert_allclose(probs.sum(-1),1,atol=2e-6)
    lca = np.asarray(pred['lca'])
    np.testing.assert_array_equal(lca[pairs],edge.argmax(-1)[pairs])
    np.testing.assert_array_equal(lca,lca.T)
    np.testing.assert_array_equal(lca.diagonal(),-1)
    np.testing.assert_array_equal(pred['mass'],node.argmax(-1))
    sides = np.asarray(pred['sig_side'])
    if sides.shape != (n,) or not np.isin(sides, [-1, 0, 1]).all():
        raise ValueError('Invalid native graFEI side assignments')
    g['grafei_lcas'][i,:keep,:keep] = lca[:keep,:keep]
    g['grafei_mass'][i,:keep] = pred['mass'][:keep]
    g['grafei_sig_side'][i,:keep] = sides[:keep]
    g['grafei_mass_prob'][i,:keep] = node[:keep]
    g['grafei_edge_prob'][i,:keep,:keep] = edge[:keep,:keep]


def check(g, lengths, caps):
    widths = table_caps(lengths,caps)
    count = len(g['events'])
    if json.loads(g.attrs['capacities']) != caps:
        raise ValueError('Inconsistent training capacities')
    for k, width in widths.items():
        if g[k].shape != (count,width) or g['mask'][k].shape != (count,width):
            raise ValueError(f'Incorrect fixed shape for {k}')
        if not np.array_equal(g['counts'][k],lengths[k]):
            raise ValueError(f'Incorrect original counts for {k}')
    s = caps['leaves']
    for k in MATRICES:
        if g[k].shape != (count,s,s):
            raise ValueError(f'Incorrect matrix shape for {k}')
    for k,(_,axes,_) in PRED.items():
        if g[k].shape != (count,)+(s,)*axes+((7,) if k.endswith('_prob') else ()):
            raise ValueError(f'Incorrect graFEI shape for {k}')
    return int((g['grafei_event']['status']==1).sum())
