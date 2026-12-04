"""Event-local ancestry, decay classification, and LCAS transformations."""
from itertools import combinations

NEUTRINOS = {12, 14, 16, 18}
MASS_CLASS = {11: 1, 13: 2, 211: 3, 321: 4, 2212: 5, 22: 6}


def children_of(parents):
    children = [[] for _ in parents]
    for i, parent in enumerate(parents):
        if parent == -1:
            continue
        if not 0 <= parent < len(parents) or parent == i:
            raise ValueError(f"Invalid mother {parent} of {i}")
        children[parent].append(i)
    # Traverse from all roots. Every node must be reachable exactly once.
    stack = [i for i, p in enumerate(parents) if p == -1]
    count = 0
    while stack:
        i = stack.pop()
        count += 1
        stack.extend(children[i])
    if count != len(parents):
        raise ValueError("Cyclic MC ancestry")
    return children


def decay_info(pdgs, parents, sample, primary=None):
    children = children_of(parents)
    active = primary if primary is not None else [True] * len(pdgs)
    species = {"charged": 521, "mixed": 511}[sample]
    roots = []
    for i, pdg in enumerate(pdgs):
        if pdg == 300553:
            bs = [j for j in children[i] if active[j] and abs(pdgs[j]) == species]
            if len(bs) == 2:
                roots.append((i, bs))
    if len(roots) != 1:
        raise ValueError(f"Expected one Upsilon(4S) with two {sample} B daughters")
    ups, bs = roots[0]
    side = [-1] * len(pdgs)
    flags = []
    for k, b in enumerate(bs):
        stack = [b]
        nu = False
        while stack:
            j = stack.pop()
            side[j] = k
            nu |= bool(active[j] and abs(pdgs[j]) in NEUTRINOS)
            stack.extend(children[j])
        # Follow the continuing B through neutral mixing or generator copies.
        # Unwrap an explicit electroweak propagator, stopping at hadrons (including charmonia).
        prompt = []
        stack = [j for j in children[b] if active[j]]
        while stack:
            j = stack.pop()
            code = abs(pdgs[j])
            ds = [d for d in children[j] if active[d]]
            if (code == species or code in (23, 24)) and ds:
                stack.extend(ds)
            else:
                prompt.append(code)
        hadronic_system = any(p >= 100 or p in (1, 2, 3, 4, 5, 21, 91, 92) for p in prompt)
        hadronic = hadronic_system and not any(11 <= p <= 18 for p in prompt)
        flags.append((b, int(hadronic), int(nu)))
    return ups, flags, side


def stage_matrix(histories, levels):
    """Build the reference stage matrix from graFEI's release-defined leaf histories."""
    ids = list(histories)
    size = len(ids)
    result = [0] * (size * size)
    for i, j in combinations(range(size), 2):
        common = None
        for a, b in zip(histories[ids[i]], histories[ids[j]]):
            if a != b:
                break
            common = a
        if common is None:
            raise ValueError("Two truth leaves have no shared ancestor")
        result[i * size + j] = result[j * size + i] = int(levels[common])
    return ids, result


def project_lcas(ids, matrix, matches):
    """Project the truth matrix into graFEI particle-list order; self-edges are ignored."""
    pos = {v: i for i, v in enumerate(ids)}
    n = len(ids)
    if len(pos) != n or len(matrix) != n*n:
        raise ValueError("Invalid truth LCAS dimensions or repeated truth ID")
    # The pinned graFEI loader uses index zero for a missing ID before masking
    # nonprimaries. Preserve this even for an unusual matched primary outside the leaf set.
    if not n and any(primary for _, primary in matches):
        raise ValueError("Primary reconstructed leaf with an empty truth LCAS")
    rows = [pos.get(mc, 0) if primary else None for mc, primary in matches]
    return [-1 if i == j else 0 if a is None or b is None else matrix[a*n+b]
            for i, a in enumerate(rows) for j, b in enumerate(rows)]
