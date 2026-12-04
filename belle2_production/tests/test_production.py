"""Offline checks. Hand-built events exercise data plumbing, not detector performance."""
import copy
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import detector
import dataset
import fixed
import physics
import production as prod


def record(mode='particles'):
    # Upsilon -> B+ B-, B+ -> pi+ pi0(gamma gamma), B- -> pi-
    pdgs = [300553, 521, -521, 211, 111, 22, 22, -211]
    parents = [-1, 0, 0, 1, 1, 4, 4, 2]
    _, bs, side = physics.decay_info(pdgs, parents, 'charged')
    truth = [[p, code, 1, 1, s, 0., 1, i/10, 0., 0., 1., 0.,0.,0.,0.,0.,0.,0.]
             for i,(p,code,s) in enumerate(zip(parents,pdgs,side))]
    ids, mat = physics.stage_matrix({3:[0,1], 5:[0,1,4], 6:[0,1,4], 7:[0,2]}, {0:6,1:5,2:5,4:1})
    leaves = [[1,0,7,1,2,3,1],[2,0,6,1,1,6,1],[2,1,-1,0,-1,0,0]]
    beam = [0.,0.,0.,10.]
    vis = [0.,0.,0.,3.]
    miss = [0.,0.,0.,7.]
    e = [1004,1,1,1,2,1,*beam,*vis,*miss,*beam,*vis,*miss,0.,49.,*([0.]*8),7.,49.,0.,3.]
    r = dict(events=e,truth=truth,b_sides=[list(x) for x in bs],leaf_map=leaves,truth_leaf_ids=ids,truth_lcas=mat,
             reco_lcas=physics.project_lcas(ids,mat,[(x[2],x[3]) for x in leaves]),fei_nodes=[],fei_candidates=[])
    # Deliberately different from the truth labels to catch swapped tensors.
    labels = np.array([[-1,3,1],[3,-1,4],[1,4,-1]])
    edge = np.eye(7)[labels.clip(0)]
    edge[np.arange(3), np.arange(3)] = 0
    r['grafei'] = dict(status=1, node=np.eye(7)[[3,6,6]].tolist(), mass=[3,6,6], sig_side=[-1,-1,-1],
                       edge=edge.tolist(), lca=labels.tolist(), extra={'graFEI_'+k:0 for k in fixed.SUMMARY_FIELDS})
    if mode == 'particles':
        r['particles'] = [[t,k,pdg,q,0.,0.,0.,1.,*([0.]*13)] for (t,k,*_),(pdg,q) in
                          zip(leaves,[(-211,-1),(22,0),(22,0)])]
    else:
        r.update(tracks=[[0,1,-1,211,0.,0.,0.,1.,0.,0.,1.]],
                 clusters=[[j,1,1.,1.,0.,0.,0.,0.,0.] for j in (0,1)],
                 track_cluster=[[0,0,.5]],detector_mc=[[1,0,7,1.],[2,0,6,.9]])
    return r, [1,r['b_sides'],truth]


def write_stream(path, r):
    with gzip.open(path,'wt') as f:
        f.write(json.dumps(r)+'\n')


class Physics(unittest.TestCase):
    def test_hadronic_charm_feeddown_and_mixing(self):
        # B0 -> anti-B0 -> D+ pi-, followed by D+ -> K0 e+ nu.
        pdg = [300553,511,-511,-511,411,-211,311,-11,12,211]
        _, sides, assignment = physics.decay_info(pdg,[-1,0,0,1,3,3,4,4,4,2],'mixed')
        self.assertEqual(sides,[(1,1,1),(2,1,0)])
        self.assertEqual(assignment[8],0)

    def test_prompt_leptons_and_tau(self):
        for prompt in ([411,-11,12], [411,15,-16], [321,13,-13], [22,22]):
            _, sides, _ = physics.decay_info([300553,521,-521,211,*prompt],[-1,0,0,1,*([2]*len(prompt))],'charged')
            self.assertEqual(sides[1][1],0)
        _, sides, _ = physics.decay_info([300553,521,-521,211,411,24,13,14],[-1,0,0,1,2,2,5,5],'charged')
        self.assertEqual(sides[1][1],0)

    def test_lcas(self):
        r,_ = record()
        self.assertEqual(r['truth_lcas'],[0,5,5,6,5,0,1,6,5,1,0,6,6,6,6,0])
        self.assertEqual(r['reco_lcas'],[-1,6,0,6,-1,0,0,0,-1])
        self.assertEqual(physics.project_lcas([5],[0],[(5,True),(5,True)]),[-1,0,0,-1])
        with self.assertRaises(ValueError):
            physics.children_of([1,0])

    def test_full_generator_mapping(self):
        _,g = record()
        rows = g[2]
        perm = [0,2,1,7,4,6,5,3]
        truth = [copy.copy(rows[j]) for j in perm]
        for row in truth:
            if row[0] >= 0:
                row[0] = perm.index(row[0])
        self.assertEqual(dataset.truth_mapping(rows,truth),[perm.index(i) for i in range(len(rows))])
        transported = copy.deepcopy(rows)
        transported[5][7] += 0.005
        transported.insert(0, [-1, 22, 0, 0, -1, *rows[5][5:]])
        for row in transported[1:]:
            if row[0] >= 0:
                row[0] += 1
        self.assertEqual(dataset.truth_mapping(rows, transported), list(range(1, len(rows) + 1)))
        # The generated daughters of a stopped K_L can be absent from the mDST.
        kaon = copy.deepcopy(rows)
        kaon[4][1] = 130
        persisted = [copy.copy(kaon[i]) for i in (0, 1, 2, 3, 4, 7)]
        persisted[4][2] |= 8
        self.assertEqual(dataset.truth_mapping(kaon, persisted), [0, 1, 2, 3, 4, -1, -1, 5])
        truth[4][1] = -1
        with self.assertRaises(ValueError):
            dataset.truth_mapping(rows,truth)


class Storage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.c = prod.load(prod.DEFAULT)
        self.c['samples'] = {'charged':1}
        self.c['analysis']['globaltag'] = 'test_tag'
        self.c['output'] = str(self.d)
        self.job = next(prod.tasks(self.c))

    def test_real_hdf5_both_modes(self):
        for mode in ('particles','tracks_clusters'):
            with self.subTest(mode=mode):
                r,g = record(mode)
                # Two candidates can share a detector leaf.
                r['fei_nodes'] = [[-1,521,0,-1,-1,-1,0,0,0,5.3],[0,-211,1,0,0,7,0,0,0,1.],
                                  [-1,-521,0,-1,-1,2,0,0,0,5.3],[2,-211,1,0,0,7,0,0,0,1.]]
                r['fei_candidates'] = [[0,1,3,.9,5.27,.01,0.,1.],[2,2,2,.4,5.26,.02,1.,0.]]
                j = dict(self.job,analysis=dict(self.c['analysis'],object_level=mode))
                a,b,dest = (self.d/s for s in ('r.gz','g.gz','test.h5'))
                write_stream(a,r); write_stream(b,g)
                dataset.pack(dest,a,b,j,{'reference':'fixture'})
                self.assertEqual(dataset.inspect(dest,j)['fei_candidates'],2)
                with h5py.File(dest) as h:
                    self.assertEqual(h['reco_lcas/data'][:].tolist(),r['reco_lcas'])
                    self.assertEqual(h['events']['missing_lab_E'][0],7.)
                    self.assertEqual('particles' in h,mode=='particles')
                    self.assertEqual('detector_mc' in h,mode=='tracks_clusters')

    def test_zero_selected_leaves(self):
        r,g = record()
        r['particles'],r['leaf_map'],r['reco_lcas'] = [],[],[]
        r['grafei'] = {'status':0}
        event = r['events']
        event[3:5] = [0,0]
        for start in (6,18):
            event[start+4:start+8] = [0.,0.,0.,0.]
            event[start+8:start+12] = event[start:start+4]
        event[30:32] = [0.,100.]
        a,b,dest = (self.d/s for s in ('r.gz','g.gz','empty.h5'))
        write_stream(a,r); write_stream(b,g)
        job = dict(self.job,analysis=self.c['analysis'])
        dataset.pack(dest,a,b,job,{})
        self.assertEqual(dataset.inspect(dest,job)['fei_zero'],1)
        with h5py.File(dest) as h:
            self.assertFalse(h['training/mask/leaf_map'][0].any())
            self.assertTrue((h['training/grafei_lcas'][0] == -2).all())
            self.assertTrue(np.isnan(h['training/grafei_edge_prob'][0]).all())

    def test_fixed_truncation_and_links(self):
        r,g = record('tracks_clusters')
        r['fei_nodes'] = [[-1,521,0,-1,-1,-1,0,0,0,5.3],[0,-211,1,0,0,7,0,0,0,1.],
                          [-1,-521,0,-1,-1,2,0,0,0,5.3],[2,-211,1,0,0,7,0,0,0,1.]]
        r['fei_candidates'] = [[0,1,3,.9,5.27,.01,0.,1.],[2,2,2,.4,5.26,.02,1.,0.]]
        caps = dict(leaves=2, generator=4, truth=5, clusters=1, fei_candidates=2, fei_nodes=3)
        job = dict(self.job,analysis=dict(self.c['analysis'],object_level='tracks_clusters',truncation=caps))
        a,b,dest = (self.d/s for s in ('r.gz','g.gz','small.h5'))
        write_stream(a,r); write_stream(b,g)
        dataset.pack(dest,a,b,job,{})
        self.assertEqual(dataset.inspect(dest,job)['grafei_evaluated'],1)
        with h5py.File(dest) as h:
            t = h['training']
            for name, full in [('truth_lcas',r['truth_lcas']),('reco_lcas',r['reco_lcas']),
                               ('grafei_lcas',r['grafei']['lca'])]:
                n = 4 if name == 'truth_lcas' else 3
                np.testing.assert_array_equal(t[name][0],np.reshape(full,(n,n))[:2,:2])
            self.assertEqual(t['counts']['leaf_map'][0],3)
            self.assertEqual(t['counts']['fei_nodes'][0],4)
            np.testing.assert_array_equal(t['mask/fei_nodes'][0],[True, True,False])
            np.testing.assert_array_equal(t['mask/fei_candidates'][0],[True,False])
            np.testing.assert_array_equal(t['leaf_map'][0]['mc_id'],[-1,-1])
            np.testing.assert_array_equal(h['leaf_map/data']['mc_id'],[7,6,-1])
            np.testing.assert_array_equal(t['truth_leaf_ids'][0],[3,-1])
            self.assertFalse(t['mask/detector_mc'][0].any())

    def test_prediction_status_outside_release_multiplicity(self):
        job = dict(self.job, analysis=self.c['analysis'])
        names = dataset.keys('particles')
        caps = fixed.capacities(job['analysis'])
        with h5py.File(self.d/'skipped.h5','w') as h:
            h.create_dataset('events',(1,),dtype=dataset.SCHEMA['events'])
            t = fixed.create(h, names, dataset.SCHEMA, 1, caps)
            event = {'passes_grafei_multiplicity':False}
            fixed.save_prediction(t,0,{'status':2},22,22,event)
            self.assertEqual(t['grafei_event']['status'][0],2)
            self.assertTrue(np.isnan(t['grafei_event']['probEdgeMean'][0]))
            self.assertTrue((t['grafei_mass'][0] == -2).all())
            self.assertTrue(np.isnan(t['grafei_edge_prob'][0]).all())
            with self.assertRaisesRegex(ValueError,'inference status'):
                fixed.save_prediction(t,0,{'status':0},22,22,event)

    def test_join_and_source_errors(self):
        r,g = record()
        j = dict(self.job,analysis=self.c['analysis'])
        a,b,dest = (self.d/s for s in ('r.gz','g.gz','bad.h5'))
        g[0] = 2
        write_stream(a,r); write_stream(b,g)
        with self.assertRaisesRegex(ValueError,'Event ID mismatch'):
            dataset.pack(dest,a,b,j,{})
        g[0] = 1
        r['leaf_map'][0][1] = 15
        write_stream(a,r); write_stream(b,g)
        with self.assertRaisesRegex(ValueError,'ordering'):
            dataset.pack(dest,a,b,j,{})

    def test_resume_after_analysis_failure_and_change_view(self):
        calls = []
        def stage(c, name, w):
            calls.append(name)
            job = json.loads((w/'job.json').read_text())
            r,g = record(job.get('analysis',{}).get('object_level','particles'))
            if name == 'simulate.py':
                (w/'mdst.root').write_bytes(b'stub; no simulation in this test')
                write_stream(w/'generator.jsonl.gz',g)
                (w/'detector_response.root').write_bytes(b'checkpoint fixture')
                audit = dict(events=1, event_calls=dict.fromkeys(detector.TRANSPORT,1),
                             response_totals=dict.fromkeys(detector.COLLECTIONS,0),
                             reco_totals=dict.fromkeys(('Tracks','ECLClusters','KLMClusters'),0))
                prod.atomic_json(w/'generation.json',dict(accepted=1,generated=2,detector=audit))
            elif len(calls)==2:
                raise RuntimeError('injected export failure')
            else:
                write_stream(w/'analysis.jsonl.gz',r)
                prod.atomic_json(w/'analysis_meta.json',{'reference_events':1})
            return .01
        base = prod.layout(self.c,[self.job])
        cfg = self.c['analysis']
        with patch.object(prod,'run_logged',side_effect=stage):
            with patch.object(prod, 'resolved_analysis', side_effect=AssertionError('FEI accessed during simulation')):
                prod.produce(self.c,self.job,base, simulation_only=True)
            with self.assertRaisesRegex(RuntimeError,'injected'):
                prod.produce(self.c,self.job,base,cfg)
            prod.produce(self.c,self.job,base,cfg)
            prod.produce(self.c,self.job,base,cfg)
            prod.produce(self.c,self.job,base,dict(cfg,object_level='tracks_clusters'))
        self.assertEqual(calls,['simulate.py','analyze.py','analyze.py','analyze.py'])
        self.assertEqual(len(list(base.rglob('events.h5'))),2)
        for h in base.rglob('events.h5'):
            with h5py.File(h) as f:
                self.assertEqual(len(f['fei_candidates/data']),0)

    def test_shard_partition(self):
        c = prod.load(prod.DEFAULT)
        jobs = list(prod.tasks(c))
        self.assertEqual(len(jobs),8)
        ids = [i for j in jobs for i in range(j['offset']+1,j['offset']+j['budget']+1)]
        self.assertEqual(len(set(ids)),len(ids))
        self.assertEqual(len({j['seed'] for j in jobs}),8)
        self.assertEqual(sum(j['target'] for j in jobs),200)
        for n in (1,3,4,16):
            self.assertEqual(sorted(j['seed'] for rank in range(n) for j in jobs[rank::n]),sorted(j['seed'] for j in jobs))
        for interactive in (True,False):
            opts = prod.slurm_options(c,interactive)
            self.assertIn('--module=cvmfs',opts)
            self.assertTrue(any(o.startswith('--image=docker:belle2/') for o in opts))
