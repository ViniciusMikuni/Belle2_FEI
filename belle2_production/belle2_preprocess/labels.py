"""B decay and pairwise ancestry targets for the Belle II particle-view export."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np


CATALOG = Path(__file__).with_name("decay_modes.json")
NATIVE = {111: 1, 443: 1, 310: 2, 421: 3, 411: 3, 431: 3,
          413: 4, 423: 4, 433: 4, 521: 5, 511: 5, 300553: 6}
NATIVE_NAMES = ["unrelated", "pi0_or_Jpsi", "KS", "D", "Dstar", "B", "Upsilon4S"]
SPECIES = {111: "pi0", 443: "Jpsi", 421: "D0", 411: "Dcharged", 431: "Ds",
           413: "Dstar_charged", 423: "Dstar0", 433: "Dsstar",
           113: "rho770", 213: "rho770", 313: "Kstar892", 323: "Kstar892",
           223: "omega", 333: "phi", 221: "eta", 331: "eta_prime"}
# Self-conjugate particles present in the reference tables. 61 is the neutral
# generator pseudo-particle used on both charge sides of the charged-B table.
SELF_CONJUGATE = {22, 61, 111, 113, 130, 221, 223, 225, 310, 331, 333, 335,
                  441, 443, 445, 10111, 10113, 10221, 10223, 10331, 10333,
                  10441, 10443, 20113, 20223, 20333, 20443, 30443,
                  100113, 100441, 100443, 9010443}
UNKNOWN_PID = -100  # Standard PyTorch cross-entropy ignore index.
FSR_OR_PHOTOS = (1 << 7) | (1 << 8)

def make_lca_vocab():
    rows = [(i, name) for i, name in enumerate(NATIVE_NAMES)]
    for code, name in SPECIES.items():
        stages = [NATIVE[code]] if code in NATIVE else range(1, 7)
        for stage in stages:
            if (stage, name) not in rows:
                rows.append((stage, name))
    return rows


LCA_VOCAB = make_lca_vocab()
FINE_ID = {key: i for i, key in enumerate(LCA_VOCAB)}
TO_NATIVE = np.array([k for k, name in LCA_VOCAB], dtype="i1")


def read_modes():
    rows = json.loads(CATALOG.read_text())["classes"]
    if len(rows) != 1825:
        raise ValueError("Invalid decay catalogue")
    lookup = {}
    for label, parent, tags, daughters in rows:
        # A neutral table can give multiple tags to identical immediate daughters.
        lookup.setdefault((parent, tuple(daughters)), label)
    return lookup


def decay_modes(mc, roots, lookup):
    parents, pdgs = mc["mother"], mc["pdg"]
    values, flavors = [], []
    for root in roots:
        i = int(root)
        visited = set()
        while True:
            if i in visited or not 0 <= i < len(mc):
                raise ValueError("Invalid generator B copy chain")
            visited.add(i)
            parent = int(pdgs[i])
            if abs(parent) not in (511, 521):
                raise ValueError("Generator side does not point to a B")
            ids = np.flatnonzero((parents == i) & (mc["primary"] != 0))
            photons = (pdgs[ids] == 22) & ((mc["status"][ids] & FSR_OR_PHOTOS) != 0)
            daughters = pdgs[ids[~photons]].tolist()
            copies = ids[np.abs(pdgs[ids]) == abs(parent)]
            if len(copies) == 0:
                break
            if len(copies) != 1 or len(daughters) != 1:
                raise ValueError("Ambiguous generator B copy or oscillation")
            i = int(copies[0])
        if parent < 0:
            daughters = [d if abs(d) in SELF_CONJUGATE else -d for d in daughters]
        values.append(lookup.get((abs(parent), tuple(sorted(daughters))), UNKNOWN_PID))
        flavors.append(parent)
    if len(values) != 2:
        raise ValueError("Expected two generator B sides")
    return values, flavors


def extended_lca(native, leaves, truth):
    """Refine usable native pairs. Missing, duplicate and legacy fallback matches
    retain their native category. Node identity, not just PDG, defines ancestry.
    """
    result = native.copy()
    mother, pdg, primary = truth["mother"], truth["pdg"], truth["primary"]
    paths = {}
    valid = np.flatnonzero((leaves["primary"] != 0) & (leaves["in_truth_lcas"] != 0))
    for index in valid:
        mc = int(leaves["mc_id"][index])
        if mc in paths:
            continue
        if not 0 <= mc < len(truth):
            raise ValueError("Invalid truth leaf index")
        path, seen = [], {mc}
        node = int(mother[mc])
        while node != -1:
            if node in seen or not 0 <= node < len(truth):
                raise ValueError("Invalid truth ancestry")
            seen.add(node)
            if primary[node]:
                path.append(node)
            node = int(mother[node])
        paths[mc] = path[::-1]

    for i, j in combinations(valid, 2):
        stage = int(native[i, j])
        a, b = int(leaves["mc_id"][i]), int(leaves["mc_id"][j])
        if stage <= 0 or a == b:
            continue
        common = native_ancestor = None
        for u, v in zip(paths[a], paths[b]):
            if u != v:
                break
            common = abs(int(pdg[u]))
            if common in NATIVE:
                native_ancestor = common
        if NATIVE.get(native_ancestor) != stage:
            continue
        # Add a new resonance only where the two branches actually diverge.
        species = SPECIES.get(common) or SPECIES.get(native_ancestor)
        code = FINE_ID.get((stage, species), stage)
        result[i, j] = result[j, i] = code
    used = result >= 0
    if not np.array_equal(TO_NATIVE[result[used]], native[used]):
        raise ValueError("Extended LCA does not project to the native target")
    return result
