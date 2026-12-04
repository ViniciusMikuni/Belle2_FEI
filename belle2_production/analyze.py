"""Run hadronic FEI, collect reco features, and compare LCAS against basf2's own writer."""
import gzip
import json
from itertools import zip_longest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import basf2 as b2
import fei
import modularAnalysis as ma
import ROOT
from ROOT import Belle2
from grafei_reference import LCASaverModule, write_hist

from belle_objects import (FEI_LISTS, LEAF_LISTS, PID, add_leaves, detector_objects, fei_objects,
                           idx, mc_snapshot, p4, particle_list, source, variable)
from physics import MASS_CLASS, NEUTRINOS, project_lcas, stage_matrix

job = json.loads(Path("job.json").read_text())
cfg = job["analysis"]
b2.set_random_seed(job["seed"] + "-analysis")
tag = cfg["globaltag"]
b2.conditions.prepend_globaltag(tag)
path = b2.create_path()
ma.inputMdst(job["mdst"], path=path)
add_leaves(path)
ma.fillParticleListFromMC("Upsilon(4S):MC", "", path=path)
ma.buildEventKinematics(path=path)
channels = fei.get_default_channels(chargedB=True, neutralB=True, hadronic=True,
                                    semileptonic=False, KLong=False, baryonic=True)
config = fei.config.FeiConfiguration(prefix=cfg["fei_prefix"], training=False, monitor=False)
path.add_path(fei.get_path(channels, config).path)
for name in FEI_LISTS:
    ma.matchMCTruth(name, path=path)
path.add_module(LCASaverModule(particle_lists=LEAF_LISTS, features=[], mcparticle_list="Upsilon(4S):MC",
                               output_file="grafei_reference.root"))


from grafei_predict import CANDIDATE, PAYLOADS, Predictions
ma.combineAllParticles(LEAF_LISTS, CANDIDATE, path=path)
predictions = Predictions()
path.add_module(predictions)


class Export(b2.Module):
    def initialize(self):
        self.out = gzip.open("analysis.jsonl.gz", "wt")

    def event(self):
        meta = Belle2.PyStoreObj("EventMetaData")
        mc, ups, bs, truth = mc_snapshot(job["sample"])
        histories, levels, _, _, _ = write_hist(mc[ups], leaf_hist={}, levels={}, hist=[],
                                                pdg={}, leaf_pdg={}, semilep_flag=False)
        ids, mat = stage_matrix(histories, levels)
        truth_ids = set(ids)
        rows, particles, leaf_ids, matches = [], [], {}, []
        vis = ROOT.Math.PxPyPzEVector(0., 0., 0., 0.)
        n_charged = 0
        for name in LEAF_LISTS:
            for p in particle_list(name):
                key = source(p)
                if key in leaf_ids:
                    raise ValueError(f"Two graFEI leaves share detector source {key}")
                leaf_ids[key] = len(rows)
                n_charged += int(key[0] == 1)
                vis += p.get4Vector()
                m = p.getMCParticle()
                b_index = int(variable("ancestorBIndex", p))
                mc_id = idx(m) if b_index >= 0 else -1
                pid = int(m.getPDG()) if mc_id >= 0 else 0
                primary = bool(mc_id >= 0 and m.isPrimaryParticle())
                rows.append([*key, mc_id, int(primary), b_index, MASS_CLASS.get(abs(pid), 0), int(mc_id in truth_ids)])
                matches.append((mc_id, primary))
                if cfg["object_level"] == "particles":
                    features = ([variable(v, p) for v in PID + ['dr', 'dz', 'x', 'y', 'z']] if key[0] == 1
                                else [float('nan')] * 10)
                    shower = ([variable(v, p) for v in ['clusterNHits', 'clusterTiming', 'clusterE9E25']]
                              if key[0] == 2 else [float('nan')] * 3)
                    particles.append([*key, int(p.getPDGCode()), int(p.getCharge()), *p4(p.get4Vector()),
                                      *features, *shower])
        kin = Belle2.PCmsLabTransform()
        beam = kin.getBeamFourMomentum()
        missing = beam - vis
        miss_cm = kin.labToCms(missing)
        nu = ROOT.Math.PxPyPzEVector(0., 0., 0., 0.)
        for p in mc:
            if p.isPrimaryParticle() and abs(p.getPDG()) in NEUTRINOS:
                if not any(d.isPrimaryParticle() and abs(d.getPDG()) in NEUTRINOS for d in p.getDaughters()):
                    nu += p.get4Vector()
        events = [meta.getExperiment(), meta.getRun(), meta.getEvent(), n_charged,
                  len(rows)-n_charged, int(n_charged < 20 and len(rows)-n_charged < 20),
                  *p4(beam), *p4(vis), *p4(missing), *p4(kin.labToCms(beam)), *p4(kin.labToCms(vis)),
                  *p4(miss_cm), miss_cm.P(), missing.M2(), *p4(nu), *p4(kin.labToCms(nu)),
                  *[variable(v, ROOT.nullptr) for v in ('missingEnergyOfEventCMS', 'missingMass2OfEvent',
                                                        'missingMomentumOfEventCMS', 'visibleEnergyOfEventCMS')]]
        nodes, candidates = fei_objects(leaf_ids)
        record = dict(grafei=predictions.result, events=events, truth=truth, b_sides=bs, leaf_map=rows, truth_leaf_ids=ids,
                      truth_lcas=mat, reco_lcas=project_lcas(ids, mat, matches),
                      fei_nodes=nodes, fei_candidates=candidates)
        if cfg["object_level"] == "particles":
            record["particles"] = particles
        else:
            record["tracks"], record["clusters"], record["track_cluster"], record["detector_mc"] = detector_objects()
        self.out.write(json.dumps(record, separators=(',', ':')) + "\n")

    def terminate(self):
        self.out.close()


def ref_values(tree, name, size):
    leaf = tree.GetLeaf(name)
    if not leaf or leaf.GetLen() != size:
        raise ValueError(f"graFEI reference has incorrect length for {name}")
    return [int(leaf.GetValue(i)) for i in range(size)]


path.add_module(Export())
b2.process(path)
f = ROOT.TFile.Open("grafei_reference.root")
if not f or f.IsZombie():
    raise RuntimeError("Unreadable graFEI reference")
tree = f.Get("Tree")
if not tree or tree.GetEntries() != job["target"]:
    raise ValueError("Reference event count mismatch")
with gzip.open("analysis.jsonl.gz", "rt") as stream:
    for entry, line in zip_longest(range(tree.GetEntries()), stream):
        if entry is None or line is None:
            raise ValueError("Reference and export event counts differ")
        tree.GetEntry(entry)
        r = json.loads(line)
        leaves = r["leaf_map"]
        if r["events"][2] != int(tree.event):
            raise ValueError("graFEI reference event ID mismatch")
        expect = {"LCA_leaves_1": r["truth_leaf_ids"], "LCAS_1": r["truth_lcas"],
                  "leaves": [x[2] for x in leaves], "primary": [x[3] for x in leaves],
                  "b_index": [x[4] for x in leaves]}
        for key, values in expect.items():
            if values != ref_values(tree, key, len(values)):
                raise ValueError(f"graFEI mismatch in event {tree.event}, branch {key}")
        n = len(leaves)
        ids = {k: i for i, k in enumerate(r["truth_leaf_ids"])}
        valid = [i for i, row in enumerate(leaves) if row[3]]
        take = [ids.get(leaves[i][2], 0) for i in valid]
        matrix = np.zeros((n, n), dtype=int)
        truth_matrix = np.array(ref_values(tree, "LCAS_1", len(ids)**2)).reshape(len(ids), len(ids))
        matrix[np.ix_(valid, valid)] = truth_matrix[np.ix_(take, take)]
        np.fill_diagonal(matrix, -1)
        if matrix.ravel().tolist() != r["reco_lcas"]:
            raise ValueError("Projected graFEI LCAS mismatch")
f.Close()
Path("analysis_meta.json").write_text(json.dumps(dict(analysis_globaltag=tag, fei_prefix=cfg["fei_prefix"],
                                                      grafei_payloads=PAYLOADS, reference_events=job["target"])))
print(b2.statistics)
