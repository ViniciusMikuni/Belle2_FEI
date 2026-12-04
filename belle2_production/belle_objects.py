"""Adapters for basf2 release-11-00-00. All indices are zero-based and event-local."""
import math

from ROOT import Belle2
from variables import variables as vm

from physics import decay_info

CHARGED = ["p+:final", "e+:final", "pi+:final", "mu+:final", "K+:final"]
LEAF_LISTS = [*CHARGED, "gamma:final"]
FEI_LISTS = ["B+:generic", "B0:generic"]
PID = ["electronID_noSVD_noTOP", "muonID_noSVD", "pionID_noSVD", "kaonID_noSVD", "protonID_noSVD"]


def idx(obj):
    return int(obj.getArrayIndex()) if obj else -1


def xyz(v):
    return [float(v.X()), float(v.Y()), float(v.Z())]


def p4(v):
    return [float(v.Px()), float(v.Py()), float(v.Pz()), float(v.E())]


def particle_list(name):
    store = Belle2.PyStoreObj(name)
    if not store.isValid():
        raise RuntimeError(f"Missing ParticleList {name}")
    return list(store.obj())


def add_leaves(path):
    import modularAnalysis as ma
    from stdPhotons import stdPhotons

    pid = 'pidIsMostLikely(0.068,0.050,0.7326,0.1315,0.0183,0.00006)>0'
    track = ' and '.join([pid, 'nCDCHits>20', 'thetaInCDCAcceptance',
                          'abs(dz)<1', 'dr<0.5', 'p<5', 'pt>0.2'])
    ma.fillParticleLists([(name, track) for name in CHARGED], path=path)
    stdPhotons('tight', path=path)
    ma.getBeamBackgroundProbability('gamma:all', 'MC15ri', path=path)
    ma.getFakePhotonProbability('gamma:all', 'MC15ri', path=path)
    photon = ('beamBackgroundSuppression>0.4 and fakePhotonSuppression>0.3 and '
              'abs(clusterTiming)<100 and abs(formula(clusterTiming/clusterErrorTiming))<2 and '
              '[[clusterReg==1 and E>0.09] or [clusterReg==2 and E>0.09] or [clusterReg==3 and E>0.14]]')
    ma.cutAndCopyList('gamma:final', 'gamma:tight', photon, path=path)
    for name in LEAF_LISTS:
        ma.matchMCTruth(name, path=path)


def mc_snapshot(sample):
    mc = list(Belle2.PyStoreArray("MCParticles"))
    pdgs = [int(p.getPDG()) for p in mc]
    parents = [idx(p.getMother()) for p in mc]
    primary = [bool(p.isPrimaryParticle()) for p in mc]
    ups, flags, sides = decay_info(pdgs, parents, sample, primary)
    rows = []
    for i, p in enumerate(mc):
        if idx(p) != i:
            raise ValueError("Non-contiguous MCParticles store")
        rows.append([parents[i], pdgs[i], int(p.getStatus()), int(primary[i]), sides[i],
                     float(p.getMass()), int(p.hasValidVertex()), *p4(p.get4Vector()),
                     *xyz(p.getProductionVertex()), *xyz(p.getDecayVertex()), float(p.getCharge())])
    return mc, ups, flags, rows


def variable(name, particle):
    return float(vm.evaluate(name, particle))


def relations(obj, target):
    edges = obj.getRelationsWith(target)
    for i in range(edges.size()):
        yield idx(edges.object(i)), float(edges.weight(i))


def detector_objects():
    tracks, clusters, cross, mc_links = [], [], [], []
    for t in Belle2.PyStoreArray("Tracks"):
        k = idx(t)
        fit = t.getTrackFitResultWithClosestMass(Belle2.Const.pion)
        values = ([int(fit.getChargeSign()), int(fit.getParticleType().getPDGCode()),
                   *xyz(fit.getMomentum()), fit.getEnergy(), fit.getD0(), fit.getZ0(), fit.getPValue()]
                  if fit else [0, 0, *([math.nan] * 7)])
        tracks.append([k, int(bool(fit)), *values])
        cross.extend([k, j, w] for j, w in relations(t, "ECLClusters"))
        mc_links.extend([1, k, j, w] for j, w in relations(t, "MCParticles"))
    for c in Belle2.PyStoreArray("ECLClusters"):
        k = idx(c)
        hyp = Belle2.ECLCluster.EHypothesisBit.c_nPhotons
        e = c.getEnergy(hyp) if c.hasHypothesis(hyp) else math.nan
        clusters.append([k, int(c.getHypotheses()), c.getEnergyRaw(), e, c.getTheta(),
                         c.getPhi(), c.getR(), c.getTime(), c.getE9oE21()])
        mc_links.extend([2, k, j, w] for j, w in relations(c, "MCParticles"))
    return tracks, clusters, cross, mc_links


def source(p):
    typ = int(p.getParticleSource())
    return typ, int(p.getMdstArrayIndex()) if typ in (1, 2, 3, 4, 8) else -1


def fei_objects(leaf_ids):
    nodes, candidates = [], []
    for name in FEI_LISTS:
        ordered = sorted(particle_list(name), key=lambda p: -p.getExtraInfo("SignalProbability"))
        for rank, p in enumerate(ordered, 1):
            root = len(nodes)
            stack = [(p, -1)]
            while stack:
                current, parent = stack.pop()
                node_id = len(nodes)
                typ, src = source(current)
                ds = list(current.getDaughters())
                nodes.append([parent, int(current.getPDGCode()), typ, src,
                              leaf_ids.get((typ, src), -1) if not ds else -1,
                              idx(current.getMCParticle()), *p4(current.get4Vector())])
                stack.extend((d, node_id) for d in reversed(ds))
            candidates.append([root, rank, int(p.getExtraInfo("decayModeID")),
                               p.getExtraInfo("SignalProbability"), variable("Mbc", p),
                               variable("deltaE", p), variable("isSignal", p), variable("mcErrors", p)])
    return nodes, candidates
