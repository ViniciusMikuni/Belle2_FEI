#!/usr/bin/env python3
"""Process a completed joint D l nu campaign into shuffled train/val/test HDF5 files.

Run: python preprocess_dlnu.py --campaign-config grafei_dlnu_campaign.yaml --workers 32
The YAML specifies the raw campaign and processed output directory. Each invocation
builds the selected dataset from the mDSTs identified by that campaign's manifest.
Each split stores the 7- and 51-class LCA targets, both FEI scores, graFEI scores,
inverse-probability event weights and the preselection normalization.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parent))
from generate_dlnu import (
    RELEASE, SCHEMA, SOURCE_NAMES, check_shard, exclusive, manifest_for, read_card,
    shard_directory, shard_jobs, truth_signal,
)
GT = 'analysis_tools_light-2603-ina'
FEI_PREFIX = 'FEIv1_2025_MC16ri_aldebaran_200'
GRA_GT = 'analysis_tools_light-2403-persian'
WIDTH = 64
SPLITS = ('train', 'val', 'test')
SOURCES = ('forced', 'generic_mixed', 'generic_charged')
# Conditional on production of a BB pair, using the release-11-00-00 EvtGen table.
F00 = 0.483122645 / (0.483122645 + 0.515122645)
BR_E, BR_MU, BR_D = 0.0214, 0.0214, 0.0938
PID = {11:1, 13:2, 211:3, 321:4, 2212:5, 22:6}
PID_VARS = ('electronID_noSVD_noTOP','muonID_noSVD','pionID_noSVD','kaonID_noSVD','protonID_noSVD')
FEATURES = ('eta','phi','log_pt_GeV','log_E_GeV','reco_pid','charge','pid_e','pid_mu','pid_pi',
            'pid_K','pid_p','tanh_dz_cm','tanh_dr_cm','log1p_cluster_hits_over_log11',
            'asinh_cluster_time_over_10ns','cluster_e9e21')
GLOBALS = ('missing_cm_px','missing_cm_py','missing_cm_pz','missing_cm_E','missing_m2',
           'visible_cm_E','n_charged','n_photons')
SCALES = (1,1,1,1,10,10,10,10)
UID = np.dtype([('campaign_id','<i4'),('sample_id','i1'),('experiment','<i4'),('run','<i4'),('event','<i4')])
# Internal ledger contains every generated event, even those with no reconstructed D l.
LEDGER = np.dtype([('key',UID),('source','i1'),('n_true','i1'),('row','<i4')])
POPULATION = np.dtype(LEDGER.descr + [('probability','<f8'), ('simulated','?'), ('priority','i1')])
ROW = np.dtype([('data','<f4',(WIDTH,16)),('global','<f4',(8,)),('particle_mask','?',(WIDTH,)),
                ('lca_labels_native','i1',(WIDTH,WIDTH)),('lca_labels','i1',(WIDTH,WIDTH)),('pid','i1'),('mc_errors','<i4'),
                ('lepton_pdg','<i4'),('signal_B_pdg','<i4'),('D_mass','<f4'),('Dl_mass','<f4'),
                ('cos_theta_BY','<f4'),('cos_TBTO','<f4'),('n_Dl_candidates','<i4'),('roe_n_particles','<i4'),
                ('fei_had_score','<f8'),('fei_sl_score','<f8'),('grafei_score','<f8'),
                ('grafei_pair_geom','<f8'),('grafei_valid_tree','i1'),
                ('belle2_lca','i1',(WIDTH,WIDTH)),('belle2_lca_prob','<f4',(WIDTH*(WIDTH-1)//2,7))])
TRACK = 'abs(dz)<3 and dr<1 and nCDCHits>20 and thetaInCDCAcceptance and p>0.05'
PHOTON = 'clusterNHits>1.5 and -0.8660<cos(clusterTheta)<0.9563 and abs(clusterTiming)<200'
ROE_TRACK = TRACK  # Appendix gives no separate charged-track WP for the graFEI mask.
ROE_PHOTON = PHOTON + ' and [[clusterReg==1 and clusterE>0.04] or [clusterReg==2 and clusterE>0.055] or [clusterReg==3 and clusterE>0.09]]'
LEP = '0.6<useCMSFrame(p)<2.4'
NATIVE = ('unmatched','pi0/Jpsi','KS','D','Dstar','B','Upsilon')
# Keep the class order used by the inclusive --extended training export.
STAGE = {111:1, 443:1, 310:2, 421:3, 411:3, 431:3, 413:4, 423:4, 433:4,
         521:5, 511:5, 300553:6}
SPECIES = {111:'pi0', 443:'Jpsi', 421:'D0', 411:'Dcharged', 431:'Ds', 413:'Dstar_charged',
           423:'Dstar0', 433:'Dsstar', 113:'rho770', 213:'rho770', 313:'Kstar892',
           323:'Kstar892', 223:'omega', 333:'phi', 221:'eta', 331:'eta_prime'}
VOCAB = list(enumerate(('unrelated','pi0_or_Jpsi','KS','D','Dstar','B','Upsilon4S')))
for _pdg, _species in SPECIES.items():
    for _stage in ([STAGE[_pdg]] if _pdg in STAGE else range(1, 7)):
        if (_stage, _species) not in VOCAB:
            VOCAB.append((_stage, _species))
CLASS_ID = {pair:i for i,pair in enumerate(VOCAB)}
SIGNAL_LIST = 'B0:dlnu'
TAG_LIST = 'B0:dlnuROE'


def reco_features(p, value):
    code = abs(p.getPDGCode())
    v = p.get4Vector()
    pt, energy = v.Pt(), v.E()
    if not (pt>0 and energy>0 and code in PID):
        raise ValueError(f'Invalid ROE input particle {code}, pT={pt}, E={energy}')
    x = [v.Eta(),v.Phi(),np.log(pt),np.log(energy),PID[code],p.getCharge()]
    if code==22:
        x.extend([0]*7)
        x.extend([np.log1p(value('clusterNHits',p))/np.log(11),np.arcsinh(value('clusterTiming',p)/10),
                  value('clusterE9E25',p)])
    else:
        x.extend(value(name,p) for name in PID_VARS)
        x.extend([np.tanh(value('dz',p)),np.tanh(value('dr',p)),0,0,0])
    if not np.all(np.isfinite(x[:6])):
        raise ValueError('Invalid ROE four-vector')
    return np.where(np.isfinite(x),x,0)


def lca_truth(ups, particles, write_hist):
    """Refine the common primary ancestor of each matched pair on the ordered ROE."""
    paths, levels, pdgs, *_ = write_hist(ups, leaf_hist={}, levels={}, hist=[], pdg={}, leaf_pdg={}, semilep_flag=False)
    ids = []
    for p in particles:
        mc = p.getMCParticle()
        ids.append(int(mc.getArrayIndex()) if mc and mc.isPrimaryParticle() else None)
    native = np.zeros((len(ids), len(ids)), dtype='i1')
    fine = native.copy()
    for i, left in enumerate(ids):
        for j, right in enumerate(ids[:i]):
            level, common, recognized = 0, None, None
            for a, b in zip(paths.get(left, ()), paths.get(right, ())):
                if a != b:
                    break
                level = levels[a]
                common = abs(pdgs[a])
                if common in STAGE:
                    recognized = common
            label = level
            if left != right and level > 0 and STAGE.get(recognized) == level:
                species = SPECIES.get(common) or SPECIES.get(recognized)
                label = CLASS_ID.get((level, species), level)
            native[i,j] = native[j,i] = level
            fine[i,j] = fine[j,i] = label
    np.fill_diagonal(native, -1)
    np.fill_diagonal(fine, -1)
    return native, fine


def select_and_export(job):
    import basf2 as b2
    import fei
    import modularAnalysis as ma
    import ROOT
    import torch
    from ROOT import Belle2
    from grafei.modules.GraFEIModule import GraFEIModule
    from grafei.modules.LCASaverModule import get_object_list, write_hist
    from variables import variables as vm

    def plist(name):
        return get_object_list(Belle2.PyStoreObj(name).obj())

    def detector_key(p):
        return int(p.getParticleSource()),int(p.getMdstArrayIndex())

    def value(name,p):
        return float(vm.evaluate(name,p))

    class CountAndChoose(b2.Module):
        def event(self):
            meta = Belle2.PyStoreObj('EventMetaData')
            ups, self.matches = truth_signal(Belle2.PyStoreArray('MCParticles'),job['source'])
            self.ups_index = int(ups.getArrayIndex())
            self.key = (job['campaign_id'],int(job['source']!=2),meta.getExperiment(),meta.getRun(),meta.getEvent())
            self.candidates = plist(SIGNAL_LIST)
            self.keep = None
            # The appendix does not specify how to break multiple-candidate ties.
            # Minimize the D mass residual across both lepton modes and both charges.
            if self.candidates and not (job['source']!=0 and self.matches):
                self.keep = min(self.candidates,key=lambda b:(abs(b.getDaughter(0).getMass()-1.86966),
                                                             int(b.getArrayIndex())))
            for b in self.candidates:
                b.addExtraInfo('dlnuSelected',int(self.keep is not None and
                                                   b.getArrayIndex()==self.keep.getArrayIndex()))

    class Graph(GraFEIModule):
        def initialize(self):
            super().initialize()
            if self.configs['model']['B_reco']!=1:
                raise ValueError('The ROE requires a neutral-B graFEI model')
            self.storeTrueInfo = False
            self.model.register_forward_hook(self.capture)

        def capture(self,module,args,outputs):
            indices = args[0].edge_index.detach().cpu().numpy()
            logits = outputs[1]
            n = len(outputs[0])
            prob = torch.softmax(logits.float(),dim=-1).detach().cpu().numpy()
            if prob.shape!=(n*(n-1),6) or not np.isfinite(prob).all():
                raise ValueError('Expected finite native neutral-B graFEI probabilities (stages 0–5)')
            self.edges = np.zeros((n,n,7),dtype='<f4')
            self.edges[indices[0],indices[1],:6] = prob

        def event(self):
            self.edges = None
            super().event()

    class Export(b2.Module):
        def initialize(self):
            self.meta = open('ledger.bin','wb')
            self.rows = open('rows.bin','wb')
            self.nrows = 0

        def event(self):
            b = choose.keep
            record = np.zeros(1,LEDGER)
            record[0] = (choose.key,job['source'],len(choose.matches),self.nrows if b is not None else -1)
            record.tofile(self.meta)
            if b is None:
                return
            out = np.zeros(1, ROW)
            row = out[0]
            tags = plist(TAG_LIST)
            if len(tags)>1:
                raise ValueError('More than one ROE for the selected D l')
            tag = tags[0] if tags else None
            leaves = get_object_list(tag.getFinalStateDaughters()) if tag and tag.getNDaughters() else []
            ranked = sorted(range(len(leaves)),key=lambda i: detector_key(leaves[i]))
            if len({detector_key(p) for p in leaves})!=len(leaves) or any(b.overlapsWith(p) for p in leaves):
                raise ValueError('Repeated ROE input or overlap with selected D l')
            row['roe_n_particles'] = len(leaves)
            ordered = [leaves[i] for i in ranked[:WIDTH]]
            n = len(ordered)
            row['particle_mask'][:n] = True
            row['lca_labels_native'].fill(-2)
            row['lca_labels'].fill(-2)
            if n:
                row['data'][:n] = [reco_features(p,value) for p in ordered]
                ups = Belle2.PyStoreArray('MCParticles')[choose.ups_index]
                native, fine = lca_truth(ups, ordered, write_hist)
                row['lca_labels_native'][:n,:n] = native
                row['lca_labels'][:n,:n] = fine
            err = value('mcErrors',b)
            row['mc_errors'] = int(err) if np.isfinite(err) else -1
            mc = b.getMCParticle()
            matched_b = bool(mc and any(int(mc.getArrayIndex()) in s for s in choose.matches))
            row['pid'] = int(matched_b and row['mc_errors'] in (0,8,2048,2056))
            row['signal_B_pdg'] = b.getPDGCode()
            row['lepton_pdg'] = b.getDaughter(1).getPDGCode()
            row['D_mass'],row['Dl_mass'] = b.getDaughter(0).getMass(), b.getMass()
            row['cos_theta_BY'] = value('cosThetaBetweenParticleAndNominalB',b)
            row['cos_TBTO'] = value('cosTBTO(continuum)',b)
            row['n_Dl_candidates'] = len(choose.candidates)
            for field,name in [('fei_had_score','B0:generic'),('fei_sl_score','B0:semileptonic')]:
                scores = [float(t.getExtraInfo('SignalProbability')) for t in plist(name)
                          if not t.overlapsWith(b) and t.hasExtraInfo('SignalProbability')]
                row[field] = max((s for s in scores if np.isfinite(s)), default=np.nan)
            row['belle2_lca'].fill(-2)
            row['belle2_lca_prob'].fill(np.nan)
            row['grafei_score'] = row['grafei_pair_geom'] = np.nan
            row['grafei_valid_tree'] = -1
            kin = Belle2.PCmsLabTransform()
            vis = ROOT.Math.PxPyPzEVector(0.,0.,0.,0.)
            for p in leaves:
                vis += p.get4Vector()
            miss = kin.labToCms(kin.getBeamFourMomentum()-vis)
            nc = sum(bool(p.getCharge()) for p in leaves)
            row['global'] = np.array([miss.Px(),miss.Py(),miss.Pz(),miss.E(),miss.M2(),
                                      kin.labToCms(vis).E(),nc,len(leaves)-nc])/SCALES
            if len(leaves)>=2:
                if graph.edges is None or not tag.hasExtraInfo('graFEI_probEdgeGeom'):
                    raise ValueError('graFEI missed a nonempty, scoreable ROE')
                row['grafei_score'] = tag.getExtraInfo('graFEI_probEdgeGeom')
                row['grafei_valid_tree'] = int(tag.getExtraInfo('graFEI_validTree'))
                # Take each native lower-triangle edge, and then put it in output slot order.
                a,bidx = np.triu_indices(n,1)
                ia,ib = np.asarray(ranked[:n])[a],np.asarray(ranked[:n])[bidx]
                prob = graph.edges[np.maximum(ia,ib),np.minimum(ia,ib)]
                row['belle2_lca_prob'][:len(a)] = prob
                hard = prob.argmax(axis=1)
                mat = row['belle2_lca'][:n,:n]
                mat[a,bidx] = mat[bidx,a] = hard
                np.fill_diagonal(mat,-1)
                i,j = np.tril_indices(len(leaves),-1)
                row['grafei_pair_geom'] = np.exp(np.log(graph.edges[i,j].max(axis=1).astype('f8')).mean())
            self.nrows += 1
            out.tofile(self.rows)

        def terminate(self):
            self.meta.close()
            self.rows.close()

    b2.set_random_seed('dlnu-preselection-v1')
    b2.conditions.append_globaltag(GRA_GT)
    b2.conditions.prepend_globaltag(GT)
    path = b2.create_path()
    ma.inputMdstList(job['files'],path=path)
    ma.fillParticleList('K+:dlnu',TRACK+' and binaryPID_noSVD(321,211)>0.6 and p>0.5',path=path)
    ma.fillParticleList('pi+:dlnu',TRACK+' and p>0.5',path=path)
    ma.fillParticleList('mu+:dlnu',TRACK+' and muonID_noSVD>0.9 and '+LEP,path=path)
    ma.fillParticleList('e+:dlnuRaw',TRACK,path=path)
    ma.applyChargedPidMVA(['e+:dlnuRaw'],path=path,trainingMode=Belle2.ChargedPidMVAWeights.ChargedPidMVATrainingMode.c_Multiclass)
    ma.applyCuts('e+:dlnuRaw','pidChargedBDTScore(11, ALL)>0.9',path=path)
    ma.fillParticleList('gamma:dlnu',PHOTON,path=path)
    for label,pcut,emax in [('Low','p<1',0.9),('High','p>=1',1.2)]:
        ma.cutAndCopyList('e+:raw'+label,'e+:dlnuRaw',pcut,path=path)
        ma.cutAndCopyList('gamma:brem'+label,'gamma:dlnu',f'E<{emax}',path=path)
        ma.correctBremsBelle('e+:brem'+label,'e+:raw'+label,'gamma:brem'+label,
                             angleThreshold=0.05,multiplePhotons=True,path=path)
    ma.copyLists('e+:dlnu',['e+:bremLow','e+:bremHigh'],path=path)
    ma.applyCuts('e+:dlnu',LEP,path=path)
    ma.reconstructDecay('D-:dlnu -> K+:dlnu pi-:dlnu pi-:dlnu','1.85<M<1.88 and useCMSFrame(p)<2.4',path=path)
    for mode,lep in enumerate(('e','mu')):
        ma.reconstructDecay(f'B0:dlnu{lep} -> D-:dlnu {lep}+:dlnu','M>3.2',dmID=mode,path=path)
    ma.copyLists(SIGNAL_LIST,['B0:dlnue','B0:dlnumu'],path=path)
    ma.matchMCTruth(SIGNAL_LIST,path=path)
    choose = CountAndChoose()
    path.add_module(choose)
    ma.applyCuts(SIGNAL_LIST,'extraInfo(dlnuSelected)==1',path=path)
    path_tag = b2.create_path()
    skimmer = path.add_module('SkimFilter',particleLists=[SIGNAL_LIST])
    skimmer.if_value('=1',path_tag,b2.AfterConditionPath.CONTINUE)
    ma.buildRestOfEvent(SIGNAL_LIST,chargedPIDPriors=[.068,.050,.7326,.1315,.0183,.00006],path=path_tag)
    continuum = ('continuum','nCDCHits>0 and useCMSFrame(p)<=3.2','p>0.05 and useCMSFrame(p)<=3.2','PDG==0')
    ma.appendROEMasks(SIGNAL_LIST,[continuum,('dlnuMask',ROE_TRACK,ROE_PHOTON,'PDG==0')],path=path_tag)
    ma.buildContinuumSuppression(list_name=SIGNAL_LIST,roe_mask='continuum',path=path_tag)
    ma.fillParticleListFromROE(TAG_LIST,'',maskName='dlnuMask',sourceParticleListName=SIGNAL_LIST,path=path_tag)
    ma.matchMCTruth(TAG_LIST,path=path_tag)
    opts = dict(cfg_path=job.get('gra_config'),param_file=job.get('gra_weights'),
                payload_config_name='graFEIConfigFile_Breco_example',payload_model_name='graFEIModelFile_Breco_example')
    graph = Graph(TAG_LIST,**opts)
    path_tag.add_module(graph)
    # The central FEI training includes semileptonic B tags with hadronically reconstructed charm.
    channels = fei.get_default_channels(chargedB=False, neutralB=True, hadronic=True, semileptonic=True,
                                        KLong=False, baryonic=True, removeSLD=True)
    path_tag.add_path(fei.get_path(channels,fei.config.FeiConfiguration(prefix=FEI_PREFIX,training=False,monitor=False)).path)
    path.add_module(Export())
    b2.process(path)

def make_batches(cfg, manifest, opts):
    from itertools import groupby
    tasks = []
    jobs = shard_jobs(cfg, manifest['run_id'])
    for source, group in groupby(jobs, key=lambda job: job['source']):
        source_jobs = list(group)
        for start in range(0, len(source_jobs), 16):
            batch = source_jobs[start:start+16]
            files = [str(shard_directory(cfg, j)/'mdst.root') for j in batch]
            for filename in files:
                if not Path(filename).is_file():
                    raise FileNotFoundError(f'Missing mDST from this generation: {filename}')
            spec = dict(files=files, campaign_id=0, source=source,
                        gra_config=opts.gra_config, gra_weights=opts.gra_weights)
            tasks.append((f'{SOURCE_NAMES[source]}-{start:06d}', spec, batch))
    return tasks


def trial_population(meta, spec, jobs, ledgers):
    """Join the selected mDST rows to this run's full generator-trial ledger."""
    blocks = []
    start = 0
    for filename, job, trials in zip(spec['files'], jobs, ledgers, strict=True):
        kept = trials['kept']
        stop = start + int(np.count_nonzero(kept))
        saved = meta[start:stop]
        start = stop
        block = np.empty(len(trials), POPULATION)
        key = block['key']
        key['campaign_id'], key['sample_id'] = spec['campaign_id'], int(job['source'] != 2)
        key['experiment'], key['run'], key['event'] = job['experiment'], job['run'], trials['event']
        positions = trials['event'].searchsorted(saved['key']['event'])
        if (not np.array_equal(np.sort(positions), np.flatnonzero(kept))
                or not np.array_equal(key[positions], saved['key'])
                or not np.array_equal(trials['n_true'][positions], saved['n_true'])
                or np.any(saved['source'] != job['source'])):
            raise ValueError(f'{filename}: generator and reconstructed event ledgers disagree')
        block['source'], block['n_true'], block['row'] = job['source'], trials['n_true'], -1
        block['row'][positions] = saved['row']
        block['probability'], block['simulated'] = trials['probability'], kept
        block['priority'] = -1 if job['source'] == 0 else trials['priority']
        blocks.append(block)
    if start != len(meta):
        raise ValueError('Worker returned events outside its input shards')
    return np.concatenate(blocks)


def process_batch(task, work, local):
    name, spec, jobs = task
    ledgers = [check_shard(Path(filename).parent, job)
               for filename, job in zip(spec['files'], jobs, strict=True)]
    folder = work/name
    folder.mkdir()
    spec_path = folder/'batch.json'
    spec_path.write_text(json.dumps(spec))
    env = dict(os.environ, DLNU_BATCH=str(spec_path), OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    prefix = [] if local else ['shifter', 'bash', str(SCRIPT.parent/'bootstrap.sh'), RELEASE]
    log_path = folder/'basf2.log'
    with log_path.open('w') as log:
        proc = subprocess.run([*prefix, 'basf2', '-p', '0', str(SCRIPT)], cwd=folder,
                              stdout=log, stderr=subprocess.STDOUT, env=env)
    if proc.returncode:
        raise RuntimeError(f'basf2 exited {proc.returncode}; see {log_path}')
    meta = np.fromfile(folder/'ledger.bin', LEDGER)
    rows = meta['row'][meta['row'] >= 0]
    if (not np.array_equal(rows, np.arange(len(rows)))
            or (folder/'rows.bin').stat().st_size != len(rows)*ROW.itemsize):
        raise ValueError(f'Incomplete basf2 batch {name}')
    trial_population(meta, spec, jobs, ledgers).tofile(folder/'population.bin')
    return folder


def apportion(n):
    a = np.array([8,1,1],dtype='i8')*n
    sizes = a//10
    sizes[np.argsort(-(a%10),kind='stable')[:n-sizes.sum()]] += 1
    return sizes


def split_events(events,seed):
    ids = events['key']
    if len(np.unique(ids))!=len(ids):
        raise ValueError('Duplicate physical event identity within an input campaign')
    split = np.empty(len(events), 'i1')
    rng = np.random.default_rng(seed)
    # Stratify on whether a row is written, so the final HDF5 rows are shuffled
    # 80/10/10 even if only a small fraction passed reconstruction. Account for
    # every other trial in exactly one split, including those skipped before Geant4.
    # Cumulative apportionment also keeps individual sources within rounding.
    for selected in (True, False):
        previous = 0
        for source in range(len(SOURCES)):
            indices = np.flatnonzero((events['source'] == source)
                                     & ((events['row'] >= 0) == selected))
            indices = indices[np.argsort(ids[indices])]
            rng.shuffle(indices)
            sizes = apportion(previous + len(indices)) - apportion(previous)
            for k, part in enumerate(np.split(indices, np.cumsum(sizes)[:-1])):
                split[part] = k
            previous += len(indices)
    return split


def weights(sources,ntrue,counts,f00):
    """Expected events per produced BB pair. Counts precede every reconstruction cut."""
    if min(counts)<=0:
        raise ValueError(f'At least one split lacks an entire source: {counts}. Supply more mDST events.')
    w = np.zeros(len(sources),'f8')
    forced = sources==0
    if np.any(ntrue[forced]<1):
        raise ValueError('Non-target event in the forced sample')
    # A double-signal BB event can enter the one-side-forced generator via either B.
    w[forced] = f00 * 2*(BR_E+BR_MU)*BR_D / (counts[0]*ntrue[forced])
    for src,frac in [(1,f00),(2,1-f00)]:
        w[(sources==src)&(ntrue==0)] = frac/counts[src]
    return w


def save_split(filename,idx,events,batch_ids,dirs,rng,campaigns,f00,seed,settings):
    import h5py
    sub = events[idx]
    counts = np.bincount(sub['source'],minlength=3)
    w = weights(sub['source'],sub['n_true'],counts,f00)
    order = np.flatnonzero(sub['row']>=0)
    rng.shuffle(order)
    sources = sub['source']
    gen = sub['n_true']>0
    keep = (sources==0)|~gen
    if np.any(~keep[order]):
        raise ValueError('Generic target event incorrectly retained')
    size = len(order)
    dtype = ROW
    # One scalar structured dataset exports through evaluate.py even when a split has one row.
    ndtype = np.dtype([('generated_by_source','<i8',(3,)),('generic_target_veto','<i8'),
                       ('simulated_by_source','<i8',(3,)),('selected','<i8'),('signal_preselection_sumw','<f8'),('background_preselection_sumw','<f8'),
                       ('f00','<f8'),('br_e','<f8'),('br_mu','<f8'),('br_D','<f8')])
    norm = np.zeros((),ndtype)
    norm[()] = (counts,np.sum(~keep),np.bincount(sources[sub['simulated']],minlength=3),size,w[gen].sum(),w[~gen].sum(),f00,BR_E,BR_MU,BR_D)
    paths = [d/'rows.bin' for d in dirs]
    # Read consecutive output blocks. Open only the input files needed for that block.
    # Each worker bundle is immutable and selected rows are addressable by fixed-size offset.
    with h5py.File(filename,'w') as h:
        h.attrs.update(schema='belle2-dlnu-v1',campaigns=json.dumps(campaigns),samples=json.dumps(['charged','mixed']),
                       sources=json.dumps(SOURCES),seed=seed,release=RELEASE,analysis_globaltag=GT,fei_prefix=FEI_PREFIX,
                       analysis_settings=json.dumps(settings,sort_keys=True),width=WIDTH,num_classes=2,extended=True)
        h.create_dataset('normalization',data=norm)
        h['normalization'].attrs.update(unit='per generated Upsilon(4S) -> BB pair; conditional BB-only mixture',
            generated_by_source_order=json.dumps(SOURCES),
            efficiency='sum(event_weight for passing pid==1) / signal_preselection_sumw',
            rejection='1 - sum(event_weight for passing generated_signal==0) / background_preselection_sumw',
            purity='sum(event_weight for passing pid==1) / sum(event_weight for all passing rows)',
            note='Wrong candidates in genuine signal events dilute purity. Missing tag scores are NaN and fail all tag cuts.')
        h.create_dataset('event_key',data=sub['key'][order])
        h.create_dataset('source_id',data=sources[order])
        h.create_dataset('generated_signal',data=gen[order])
        h.create_dataset('n_generated_signal_B',data=sub['n_true'][order])
        p_keep = sub['probability'][order]
        h.create_dataset('generator_keep_probability', data=p_keep)
        h.create_dataset('generator_priority', data=sub['priority'][order])
        h['generator_priority'].attrs['meaning'] = '-1 forced signal; 0 control stratum; 1 priority stratum'
        h.create_dataset('event_weight',data=w[order] / p_keep)
        out={}
        for col in dtype.names:
            dt=dtype[col]
            base,tail=dt.subdtype or (dt,())
            out[col]=h.create_dataset(col,(size,*tail),dtype=base)
        h['lca_labels'].attrs['id_to_native_and_species']=json.dumps(VOCAB)
        h['lca_labels_native'].attrs['id_to_native_and_species']=json.dumps(list(enumerate(NATIVE)))
        h['data'].attrs['features']=json.dumps(FEATURES)
        h['global'].attrs.update(features=json.dumps(GLOBALS),scale_divisors=SCALES,scope='selected signal candidate ROE before truncation')
        h['grafei_score'].attrs['definition']='release extraInfo(graFEI_probEdgeGeom), full ROE'
        h['grafei_pair_geom'].attrs['definition']='exp(mean(log(max native edge probability))) over distinct pairs, full ROE'
        h['belle2_lca_prob'].attrs['pair_order']='upper triangle of retained slots, native lower triangle sampled before reordering; 7 columns, stage 6 absent in neutral-B model'
        h['pid'].attrs['definition']='Selected signal-side D l matched to generated target B, mcErrors in {0,8,2048,2056}'
        h['event_weight'].attrs['definition']='Forced: f00 * 2 * (BR_e+BR_mu) * BR_D / (Nforced * n_generated_signal_B); retained generic: production fraction / (Ngenerated(source) * generator_keep_probability)'
        for start in range(0,size,256):
            loc = idx[order[start:start+256]]
            buf = np.empty(len(loc),dtype)
            batch = batch_ids[loc]
            for j in np.unique(batch):
                hit=batch==j
                part=np.memmap(paths[j],mode='r',dtype=dtype)
                buf[hit] = part[events['row'][loc[hit]]]
                del part
            for col,ds in out.items():
                ds[start:start+len(buf)] = buf[col]
    return size


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--campaign-config',type=Path,required=True,help='joint generation card')
    p.add_argument('--workers',type=int,default=1,help='concurrent single-core basf2 processes on this node')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--f00',type=float,default=F00,help='neutral fraction conditional on BB; default is the release EvtGen table')
    p.add_argument('--gra-config',help='optional config of the neutral-B graFEI model')
    p.add_argument('--gra-weights',help='matching graFEI weight file (default is the public B-reco example)')
    p.add_argument('--local',action='store_true',help='use an already configured release instead of Shifter')
    a=p.parse_args()
    cfg = read_card(a.campaign_config.resolve())
    manifest = manifest_for(cfg, 'complete')
    if a.workers<1 or not 0<a.f00<1 or bool(a.gra_config)!=bool(a.gra_weights):
        p.error('Specify positive workers, 0<f00<1, and both or neither graFEI model files')
    if a.local and os.getenv('BELLE2_RELEASE')!=RELEASE:
        p.error(f'--local requires {RELEASE}')
    if not a.local and not (SCRIPT.parent/'bootstrap.sh').is_file():
        p.error('Place preprocess_dlnu.py beside the production bootstrap.sh')
    if a.gra_config:
        a.gra_config=str(Path(a.gra_config).resolve(strict=True))
        a.gra_weights=str(Path(a.gra_weights).resolve(strict=True))
    out = Path(cfg['processed_output'])
    out.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(out.parent/('.'+out.name+'.preprocess.lock')):
        if out.exists():
            raise FileExistsError(f'{out} exists. Choose an unused processed_output in the card.')
        tasks = make_batches(cfg, manifest, a)
        work = Path(tempfile.mkdtemp(prefix=out.name+'.work-', dir=out.parent))
        print(f'{len(tasks)} basf2 batches. Logs: {work}', flush=True)
        dirs = []
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for d in pool.map(lambda task: process_batch(task, work, a.local), tasks):
                dirs.append(d)
                print(f'Completed {len(dirs)}/{len(tasks)} basf2 batches', flush=True)
        parts = [np.fromfile(d/'population.bin', POPULATION) for d in dirs]
        events = np.concatenate(parts)
        batch_ids = np.repeat(np.arange(len(parts), dtype=np.int32), [len(x) for x in parts])
        del parts
        generated = np.bincount(events['source'], minlength=3)
        simulated = np.bincount(events['source'][events['simulated']], minlength=3)
        if (dict(zip(SOURCE_NAMES, generated)) != manifest['generated']
                or dict(zip(SOURCE_NAMES, simulated)) != manifest['simulated']):
            raise ValueError('Preprocessing event totals disagree with the completed generation')
        split = split_events(events, a.seed)
        rng = np.random.default_rng(a.seed+1)
        dataset = work/'dataset'
        settings = dict(generator_schema=SCHEMA, generation_run_id=manifest['run_id'],
                        grafei_config=a.gra_config, grafei_weights=a.gra_weights, grafei_payload_tag=GRA_GT,
                        source_digest=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
                        signal_track_cut=TRACK, signal_photon_cut=PHOTON, roe_track_cut=ROE_TRACK,
                        roe_photon_cut=ROE_PHOTON, candidate_choice='minimum abs(M_D-1.86966), then Particle array index',
                        electron_brems='correctBremsBelle 0.05 rad, multiple photons; p=1 GeV assigned to high-p branch')
        for k, name in enumerate(SPLITS):
            dest = dataset/name
            dest.mkdir(parents=True)
            n = save_split(dest/'events.h5', np.flatnonzero(split==k), events, batch_ids, dirs, rng,
                           [cfg['campaign']], a.f00, a.seed, settings)
            print(f'{name}: {n} selected events', flush=True)
        dataset.rename(out)
        shutil.rmtree(work)


if __name__=='__main__':
    if os.environ.get('DLNU_BATCH'):
        select_and_export(json.loads(Path(os.environ['DLNU_BATCH']).read_text()))
    else:
        main()


