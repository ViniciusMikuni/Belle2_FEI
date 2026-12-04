#!/usr/bin/env python3
"""Write one shuffled OmniLearned HDF5 file per split with contiguous, uncompressed datasets.

belle2_lca_prob holds seven native graFEI probabilities per unordered pair.
The first n*(n-1)//2 entries follow the upper triangle of the n selected
particle slots. Padding and events without graFEI inference are filled with NaN.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import zlib

import h5py
import numpy as np

from features import FEI, NODE, OPTIONAL, PID, UID, best_fei, features
from labels import CATALOG, FSR_OR_PHOTOS, LCA_VOCAB, NATIVE_NAMES, extended_lca

FEATURES = ["eta", "phi", "log_pt_GeV", "log_E_GeV", "reco_pid", "charge", *OPTIONAL]
# (production field, physical unit, divisor applied to the stored value)
GLOBAL_FIELDS = (
    ("missing_cm_px", "GeV/c", 1), ("missing_cm_py", "GeV/c", 1),
    ("missing_cm_pz", "GeV/c", 1), ("missing_cm_E", "GeV", 1),
    ("missing_m2", "GeV^2/c^4", 10), ("visible_cm_E", "GeV", 10),
    ("n_charged", "count", 10), ("n_photons", "count", 10),
)
GLOBALS = [name for name, unit, divisor in GLOBAL_FIELDS]
GLOBAL_UNITS = [unit for name, unit, divisor in GLOBAL_FIELDS]
GLOBAL_DIVISORS = np.array([divisor for name, unit, divisor in GLOBAL_FIELDS], dtype="<f4")
GLOBAL_SCOPE = "All selected graFEI charged particles and photons before particle-array truncation"
GLOBAL_DEFINITION = ("Visible four-momentum is the sum over the selected reconstructed particles. "
                     "Missing four-momentum is beam minus visible. Momentum and energy components "
                     "are in the collision CM frame. Missing mass squared is signed.")
REFERENCE = json.loads(CATALOG.read_text())
REFERENCE_CLASSES = 1825
if [row[0] for row in REFERENCE["classes"]] != list(range(REFERENCE_CLASSES)):
    raise ValueError("Expected the release-11-00-00 reference decay_modes.json beside preprocess.py")

# PDG entries in release-11-00-00 framework/particledb/data/evt.pdl.
# Use signed particle/antiparticle entries to fold charge-conjugate channels,
# including daughters outside the two reference B decay tables.
REFERENCE_DAUGHTERS = {abs(d) for _, _, _, daughters in REFERENCE["classes"] for d in daughters}
KNOWN_PDGS = REFERENCE_DAUGHTERS | {
    5, 6, 7, 8, 17, 18, 21, 23, 24, 25, 32, 33, 34, 35, 36, 37, 41, 43, 44, 81, 82, 83, 84, 85,
    86, 87, 88, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 115, 117, 119, 150, 217, 219, 227, 229,
    317, 319, 327, 329, 337, 350, 435, 510, 511, 513, 515, 521, 523, 525, 530, 531, 533, 535,
    541, 543, 545, 551, 553, 555, 557, 1103, 1114, 2114, 2214, 2224, 3101, 3103, 3112, 3114,
    3124, 3126, 3201, 3203, 3212, 3214, 3216, 3222, 3224, 3303, 3312, 3314, 3322, 3324, 3334,
    4114, 4124, 4132, 4201, 4203, 4212, 4214, 4232, 4312, 4314, 4322, 4324, 4332, 4334, 4403,
    4412, 4414, 4422, 4424, 4432, 4434, 5101, 5103, 5112, 5114, 5122, 5132, 5201, 5203, 5212,
    5214, 5222, 5224, 5232, 5301, 5303, 5312, 5314, 5322, 5324, 5332, 5334, 5401, 5403, 5503,
    10022, 10115, 10215, 10225, 10315, 10325, 10511, 10513, 10521, 10523, 10531, 10533, 10541,
    10543, 10551, 10553, 10555, 13122, 13124, 13126, 13212, 13214, 14122, 20022, 20315, 20325,
    20513, 20523, 20533, 20543, 20553, 20555, 23122, 23212, 30113, 30221, 30223, 30363, 30553,
    30643, 30653, 33122, 43122, 53122, 88511, 99513, 99523, 100111, 100211, 100221, 100223,
    100313, 100331, 100333, 100551, 100553, 100555, 100557, 110551, 110553, 110555, 120553,
    120555, 130553, 200551, 200553, 200555, 210551, 210553, 220553, 300553, 9000111, 9000113,
    9000211, 9000213, 9000221, 9000443, 9000553, 9010111, 9010113, 9010211, 9010213, 9010221,
    9010553, 9020221, 9020443, 9030221, 9042413, 9050225, 9052513, 9060225, 9080225, 9090225,
    9152513, 9910445, 9920443, 480000000, 1000010020, 1000010030, 1000020030, 1000020040,
}
SELF_CONJUGATE = {
    21, 22, 23, 25, 32, 33, 35, 36, 43, 61, 81, 83, 88, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99,
    111, 113, 115, 117, 119, 130, 150, 221, 223, 225, 227, 229, 310, 331, 333, 335, 337, 350,
    441, 443, 445, 510, 530, 551, 553, 555, 557, 10022, 10111, 10113, 10115, 10221, 10223,
    10225, 10331, 10333, 10441, 10443, 10551, 10553, 10555, 20022, 20113, 20223, 20333, 20443,
    20553, 20555, 30113, 30221, 30223, 30443, 30553, 100111, 100113, 100221, 100223, 100331,
    100333, 100441, 100443, 100551, 100553, 100555, 100557, 110551, 110553, 110555, 120553,
    120555, 130553, 200551, 200553, 200555, 210551, 210553, 220553, 300553, 9000111, 9000113,
    9000221, 9000443, 9000553, 9010111, 9010113, 9010221, 9010443, 9010553, 9020221, 9020443,
    9030221, 9050225, 9060225, 9080225, 9090225, 9910445, 9920443, 480000000,
}
SPLITS = ("train", "val", "test")
SAMPLES = ("charged", "mixed")
HEADER = struct.Struct("<II")  # destination row and compressed event bytes
BLOCK = 32
ROUTE = np.dtype([("batch", "<i4"), ("row", "<i4")])
SCHEMA = "belle2-omnilearned-v3"


def record_type(width, extended):
    fields = [
        ("event_key", UID), ("data", "<f4", (width, len(FEATURES))),
        ("particle_mask", "?", (width,)), ("global", "<f4", (len(GLOBALS),)),
        ("pid", "<i4", (2,)), ("b_pdg_at_decay", "<i4", (2,)),
        ("leaf_b_side", "i1", (width,)), ("lca_labels", "i1", (width, width)),
        ("belle2_lca", "i1", (width, width)), ("grafei_status", "i1"),
        ("grafei_valid_tree", "i1"), ("belle2_fei", FEI),
    ]
    if extended:
        fields.append(("lca_labels_native", "i1", (width, width)))
    return np.dtype(fields)


def write_global_attrs(dataset):
    dataset.attrs.update(features=json.dumps(GLOBALS), physical_units=json.dumps(GLOBAL_UNITS),
                         scale_divisors=GLOBAL_DIVISORS, scope=GLOBAL_SCOPE, definition=GLOBAL_DEFINITION)


def read_global_layout(dataset):
    attrs = dataset.attrs
    names = json.loads(attrs["features"])
    divisors = np.asarray(attrs["scale_divisors"])
    units = json.loads(attrs["physical_units"])
    if (dataset.file.attrs["schema"] != SCHEMA or names != GLOBALS or
            dataset.ndim != 2 or dataset.shape[1] != len(names) or
            not np.array_equal(divisors, GLOBAL_DIVISORS) or units != GLOBAL_UNITS):
        raise ValueError(f"Inconsistent selected-particle global schema in {dataset.file.filename}")
    return names, divisors, units


def mode_lookup(rows):
    lookup = {}
    for label, parent, tags, daughters in rows:
        lookup.setdefault((parent, tuple(daughters)), label)
    return lookup


def decay_signatures(mc, roots):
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
        if not daughters:
            raise ValueError("Decaying B has no generator daughters")
        key_parent = parent
        if parent < 0 and all(abs(d) in KNOWN_PDGS for d in daughters):
            daughters = [d if abs(d) in SELF_CONJUGATE else -d for d in daughters]
            key_parent = abs(parent)
        # Preserve the signed decay as generated if conjugation is undefined.
        values.append((key_parent, tuple(sorted(daughters))))
        flavors.append(parent)
    if len(values) != 2:
        raise ValueError("Expected two generator B sides")
    return values, flavors


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def input_files(args):
    paths = set()
    for value in args:
        p = Path(value).expanduser().resolve()
        if p.is_file():
            paths.add(p)
        elif p.is_dir():
            paths.update(q for q in p.rglob("events.h5")
                         if not any(".partial-" in part for part in q.relative_to(p).parts))
        else:
            raise ValueError(f"Input does not exist: {p}")
    return sorted(paths)


def discover(inputs, campaign, inclusive_only=False):
    sources, keys, campaigns, seen = [], [], [], {}
    reference = None
    for p in input_files(inputs):
        with h5py.File(p, "r") as h:
            if h.attrs.get("schema") == SCHEMA:
                continue  # A processed split can live below the same search root.
            if h.attrs.get("schema") != "belle2-decays-v2" or not h.attrs.get("complete"):
                raise ValueError(f"Incomplete or incompatible production file: {p}")
            job = json.loads(h.attrs["job"])
            if campaign is not None and job["campaign"] != campaign:
                continue
            if job["analysis"]["object_level"] != "particles":
                continue
            provenance = json.loads(h.attrs["provenance"])
            if inclusive_only:
                if (job["selection"] != "inclusive" or job["campaign"].endswith("-smoke")
                        or job.get("process", "generic") != "generic" or "evtgen_decay_table" in job):
                    continue
                simulation = provenance.get("simulation")
                if not isinstance(simulation, dict):
                    raise ValueError(f"Missing simulation provenance for inclusive selection in {p}")
                # The process launcher uses selection=inclusive for forced decays too.
                if "signal_definition" in simulation:
                    continue
            caps = json.loads(h["training"].attrs["capacities"])
            cfg = dict(release=job["release"], analysis=job["analysis"],
                       background=job["background"], selection=job["selection"],
                       tags=job["simulation_globaltags"], grafei_payloads=provenance["grafei_payloads"],
                       leaves=int(caps["leaves"]))
            if reference is None:
                reference = cfg
            if cfg != reference:
                raise ValueError(f"Incompatible physics, reconstruction or truncation settings in {p}")
            if job["release"] != "release-11-00-00":
                raise ValueError(f"Decay catalogue is pinned to release-11-00-00, got {job['release']}")
            identity = (job["campaign"], job["sample"], job["experiment"], job["run"], job["shard"])
            if identity in seen:
                if sha(p) != sha(seen[identity]):
                    raise ValueError(f"Conflicting copies of shard {identity}: {p} and {seen[identity]}")
                continue
            seen[identity] = p
            n = len(h["events"])
            if n != job["target"] or n != len(h["training/reco_lcas"]):
                raise ValueError(f"Event count mismatch in {p}")
            c = job["campaign"]
            if c not in campaigns:
                campaigns.append(c)
            sample = SAMPLES.index(job["sample"])
            key = np.empty(n, UID)
            key["campaign_id"], key["sample_id"] = campaigns.index(c), sample
            for col in ("experiment", "run", "event"):
                key[col] = h["events"].fields(col)[:]
            stat = p.stat()
            sources.append((str(p), stat.st_size, stat.st_mtime_ns))
            keys.append(key)
    if not keys or not sum(map(len, keys)):
        detail = " generic inclusive" if inclusive_only else ""
        raise ValueError(f"No completed{detail} particle-view production events found")
    # Campaign IDs and sorting are independent of discovery order and installation path.
    ordered = sorted(campaigns)
    remap = np.array([ordered.index(c) for c in campaigns])
    for key in keys:
        key["campaign_id"] = remap[key["campaign_id"]]
    return sources, keys, ordered, reference


def apportion(total, weights):
    """Largest-remainder integer allocation; ties use train, val, test order."""
    weights = np.array(weights, dtype=np.int64)
    nums = total * weights
    base, remainders = nums // weights.sum(), nums % weights.sum()
    priority = np.argsort(-remainders, kind="stable")
    base[priority[:int(total-base.sum())]] += 1
    return base


def split_plan(keys, seed, batch_size):
    ids = np.concatenate(keys)
    order = np.argsort(ids, kind="stable")
    ordered = ids[order]
    if (ordered[1:] == ordered[:-1]).any():
        raise ValueError("Duplicate physical event across distinct production shards")
    rng = np.random.default_rng(seed)
    total = apportion(len(ids), [8, 1, 1])
    charged = np.count_nonzero(ids["sample_id"] == 0)
    charged_split = apportion(charged, total)
    groups = [[] for _ in SPLITS]
    for sample, counts in enumerate((charged_split, total-charged_split)):
        rows = rng.permutation(order[ordered["sample_id"] == sample])
        for g, sub in zip(groups, np.split(rows, np.cumsum(counts)[:-1])):
            g.append(sub)
    plan = np.empty(len(ids), ROUTE)
    output = []
    for split, parts in zip(SPLITS, groups):
        rows = rng.permutation(np.concatenate(parts))
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start+batch_size]
            plan["batch"][batch] = len(output)
            plan["row"][batch] = np.arange(len(batch))
            output.append((split, len(batch)))
    return np.split(plan, np.cumsum([len(k) for k in keys])[:-1]), output


def ragged_block(h, name, start, stop, fields=None):
    group = h[name]
    offsets = group["offsets"][start:stop+1]
    dataset = group["data"]
    if fields is not None:
        dataset = dataset.fields(fields)
    data = dataset[offsets[0]:offsets[-1]]
    return np.split(data, offsets[1:-1]-offsets[0])


def scan_mode_group(task):
    path, sources = task
    if path.is_file():
        return path
    lookup = mode_lookup(REFERENCE["classes"])
    next_id = REFERENCE_CLASSES
    extra, ids, flavors = [], [], []
    for filename, size, timestamp in sources:
        with h5py.File(filename, "r") as h:
            n = len(h["events"])
            source_ids = np.empty((n, 2), dtype="<i4")
            source_flavors = np.empty((n, 2), dtype="<i2")
            for start in range(0, n, BLOCK):
                stop = min(start+BLOCK, n)
                gen = ragged_block(h, "generator", start, stop, ["mother", "pdg", "primary", "status"])
                roots = ragged_block(h, "gen_b_sides", start, stop)
                for row, (mc, bs) in enumerate(zip(gen, roots), start):
                    try:
                        signatures, source_flavors[row] = decay_signatures(mc, bs["mc_id"])
                    except ValueError as exc:
                        raise ValueError(f"{filename}, generator row {row}: {exc}") from exc
                    for side, signature in enumerate(signatures):
                        if signature not in lookup:
                            lookup[signature] = next_id
                            extra.append(signature)
                            next_id += 1
                        source_ids[row, side] = lookup[signature]
            ids.append(source_ids)
            flavors.append(source_flavors)
        st = Path(filename).stat()
        if (st.st_size, st.st_mtime_ns) != (size, timestamp):
            raise ValueError(f"Production shard changed while reading {filename}")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, ids=np.concatenate(ids), flavors=np.concatenate(flavors),
                            signatures=np.frombuffer(json.dumps(extra).encode(), dtype=np.uint8))
    os.replace(temp, path)
    return path


def extra_signatures(cache):
    return [(p, tuple(ds)) for p, ds in json.loads(cache["signatures"].tobytes())]


def resolve_modes(work, sources, keys, workers):
    """Collect distinct signatures across the full input before assigning final IDs."""
    jobs = [(work/f"modes-{i//16:05d}.npz", sources[i:i+16]) for i in range(0, len(sources), 16)]
    paths = parallel(scan_mode_group, jobs, workers, "Indexed generator mode groups")
    rows = list(REFERENCE["classes"])
    lookup = {}
    extra = set()
    for p in paths:
        with np.load(p, allow_pickle=False) as cache:
            extra.update(extra_signatures(cache))
    for parent, ds in sorted(extra):
        label = len(rows)
        rows.append([label, parent, [], list(ds)])
        lookup[(parent, ds)] = label
    modes, flavors = [], []
    for p in paths:
        with np.load(p, allow_pickle=False) as cache:
            remap = np.array([lookup[k] for k in extra_signatures(cache)], dtype="<i4")
            ids = cache["ids"]
            is_new = ids >= REFERENCE_CLASSES
            ids[is_new] = remap[ids[is_new] - REFERENCE_CLASSES]
            modes.append(ids)
            flavors.append(cache["flavors"])
    boundaries = np.cumsum([len(k) for k in keys])[:-1]
    return rows, np.split(np.concatenate(modes), boundaries), np.split(np.concatenate(flavors), boundaries)


def grafei_pairs(probabilities, mask, hard, status):
    """One native probability vector for each unordered pair of retained input particles."""
    if status not in (0, 1, 2):
        raise ValueError(f"Unknown graFEI status {status}")
    if status != 1:
        return np.empty((0, 7), dtype="<f4")

    slots = np.flatnonzero(mask)
    left, right = np.triu_indices(len(slots), 1)
    a, b = slots[left], slots[right]
    # Native graFEI uses the lower triangle. Export in upper-triangle pair order.
    scores = np.asarray(probabilities[b, a], dtype="<f4")
    if (not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or not np.allclose(scores.sum(axis=-1), 1, rtol=0, atol=2e-6)
            or not np.array_equal(scores.argmax(axis=-1), hard[a, b])
            or not np.array_equal(hard[a, b], hard[b, a])):
        raise ValueError("graFEI probabilities do not match the stored hard predictions")
    return scores


def convert_source(source, keys, route, modes, flavors, width, extended):
    typ = record_type(width, extended)
    with h5py.File(source[0], "r") as h:
        g = h["training"]
        score_store = g.get("grafei_edge_prob")
        if score_store is not None and score_store.shape != (len(keys), width, width, 7):
            raise ValueError(f"Expected training/grafei_edge_prob with shape ({len(keys)}, {width}, {width}, 7)")
        for start in range(0, len(keys), BLOCK):
            stop = min(start+BLOCK, len(keys))
            sl = slice(start, stop)
            records = np.zeros(stop-start, dtype=typ)
            records["event_key"] = keys[sl]
            mask = g["mask/particles"][sl]
            records["particle_mask"] = mask
            records["data"] = features(g["particles"][sl], mask)[..., :len(FEATURES)]
            events = h["events"][sl]
            raw = np.column_stack([events[k] for k in GLOBALS]).astype("<f4")
            records["global"] = raw / GLOBAL_DIVISORS
            native = g["reco_lcas"][sl]
            records["lca_labels"] = native
            leaves = ragged_block(h, "leaf_map", start, stop)
            truth_fields = ["mother", "pdg", "primary", "side"] if extended else ["side"]
            truth = ragged_block(h, "truth", start, stop, truth_fields)
            gen_to_truth = ragged_block(h, "gen_to_truth", start, stop)
            records["leaf_b_side"] = -1
            if extended:
                records["lca_labels_native"] = native
            records["belle2_lca"] = g["grafei_lcas"][sl]
            state = g["grafei_event"][sl]
            if np.any(state["status"] == 1):
                if score_store is None:
                    raise ValueError("Missing training/grafei_edge_prob for evaluated graFEI events")
                probabilities = score_store[sl]
            else:
                probabilities = [None] * len(state)
            records["grafei_status"] = state["status"]
            records["grafei_valid_tree"] = np.where(state["status"] == 1, state["validTree"], -1)
            roots = ragged_block(h, "gen_b_sides", start, stop)
            records["pid"], records["b_pdg_at_decay"] = modes[sl], flavors[sl]
            candidates = ragged_block(h, "fei_candidates", start, stop)
            node_offsets = h["fei_nodes/offsets"][start:stop+1]
            node_store = h["fei_nodes/data"]
            for j, record in enumerate(records):
                nvis = int(mask[j].sum())
                particles = leaves[j][:nvis]
                root_ids = gen_to_truth[j][roots[j]["mc_id"]]
                if np.any(root_ids < 0):
                    raise ValueError("Generator B side missing from persisted truth")
                mdst_sides = truth[j]["side"][root_ids]
                if set(mdst_sides) != {0, 1}:
                    raise ValueError("Ambiguous generator-to-mDST B side mapping")
                matched = np.flatnonzero((particles["primary"] != 0) & (particles["mc_id"] >= 0))
                native_side = truth[j]["side"][particles["mc_id"][matched]]
                from_b = native_side >= 0
                record["leaf_b_side"][matched[from_b]] = np.argsort(mdst_sides)[native_side[from_b]]
                if extended:
                    record["lca_labels"] = extended_lca(native[j], particles, truth[j])
                info, nodes = best_fei(candidates[j], node_store, int(node_offsets[j]),
                                       int(node_offsets[j+1]), nvis)
                record["belle2_fei"] = info
                scores = grafei_pairs(probabilities[j], mask[j], record["belle2_lca"], record["grafei_status"])
                yield route[start+j], record, nodes, scores
    stat = Path(source[0]).stat()
    if (stat.st_size, stat.st_mtime_ns) != source[1:]:
        raise ValueError(f"Input changed while processing: {source[0]}")


def map_group(task):
    path, pieces, width, extended = task
    if path.exists():
        with ZipFile(path) as archive:
            return json.loads(archive.read("info"))
    bins = defaultdict(bytearray)
    max_nodes = count = 0
    for source, keys, route, modes, flavors in pieces:
        try:
            for dest, record, nodes, scores in convert_source(source, keys, route, modes, flavors, width, extended):
                packed = zlib.compress(record.tobytes() + nodes.tobytes() + scores.tobytes(), level=1)
                buf = bins[int(dest["batch"])]
                buf.extend(HEADER.pack(int(dest["row"]), len(packed)))
                buf.extend(packed)
                max_nodes = max(max_nodes, len(nodes))
                count += 1
        except Exception as exc:
            raise RuntimeError(f"Converting {source[0]}: {exc}") from exc
    info = {"max_nodes": max_nodes, "count": count, "outputs": sorted(bins)}
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w", allowZip64=True) as archive:
        for number, buf in bins.items():
            archive.writestr(str(number), buf)
        archive.writestr("info", json.dumps(info))
    os.replace(tmp, path)
    return info


def split_stats(h):
    pid = h["pid"]
    if pid.shape != (len(h["event_key"]), 2):
        raise ValueError(f"Invalid pid shape in {h.filename}")
    classes = int(h.attrs["num_classes"])
    counts = np.zeros((2, classes), dtype="<i8")
    for start in range(0, len(pid), 65536):
        ids = pid[start:start + 65536]
        if np.any(ids < 0) or np.any(ids >= classes):
            raise ValueError(f"Invalid classification labels in {h.filename}")
        for side in range(2):
            counts[side] += np.bincount(ids[:, side], minlength=classes)
    return int(h.attrs["fei_found"]), int(h.attrs["grafei_evaluated"]), counts


def shuffled_batch(number, size, parts):
    """Read just one work batch, in its final deterministic event order."""
    packed = [None] * size
    for part in parts:
        with ZipFile(part) as archive:
            buf = memoryview(archive.read(str(number)))
        pos = 0
        while pos < len(buf):
            row, n = HEADER.unpack_from(buf, pos)
            pos += HEADER.size
            if row >= size or packed[row] is not None or pos+n > len(buf):
                raise ValueError(f"Invalid or duplicate shuffled row in {part}")
            packed[row] = bytes(buf[pos:pos+n])
            pos += n
    if any(item is None for item in packed):
        raise ValueError(f"Missing shuffled rows for batch {number}")
    return packed


def create_split(h, size, width, extended, node_cap, campaigns, n_classes):
    typ = record_type(width, extended)
    h.attrs.update(schema=SCHEMA, extended=extended, campaigns=json.dumps(campaigns),
                   samples=json.dumps(SAMPLES), num_classes=n_classes)
    for name in typ.names:
        dt = typ.fields[name][0]
        scalar, tail = dt.subdtype or (dt, ())
        h.create_dataset(name, (size, *tail), dtype=scalar)
    h.create_dataset("belle2_fei_nodes", (size, node_cap), dtype=NODE)
    capacity = width * (width - 1) // 2
    grafei = h.create_dataset("belle2_lca_prob", (size, capacity, 7), dtype="<f4", fillvalue=np.nan)
    grafei.attrs["classes"] = json.dumps(NATIVE_NAMES)
    grafei.attrs["pair_order"] = "Upper triangle over ascending particle_mask slots, excluding diagonal; real pairs first"
    grafei.attrs["missing"] = "NaN for padding and skipped graFEI inference"
    h["data"].attrs["features"] = json.dumps(FEATURES)
    h["data"].attrs["abs_pdg_to_pid"] = json.dumps(PID)
    write_global_attrs(h["global"])
    vocab = LCA_VOCAB if extended else list(enumerate(NATIVE_NAMES))
    h["lca_labels"].attrs["id_to_native_and_species"] = json.dumps(vocab)


def write_batch(datasets, base, packed, typ, node_cap):
    grafei = datasets["belle2_lca_prob"]
    found = evaluated = 0
    for start in range(0, len(packed), BLOCK):
        stop = min(len(packed), start+BLOCK)
        dest = slice(base + start, base + stop)
        records = np.empty(stop-start, typ)
        trees = np.zeros((stop-start, node_cap), NODE)
        for col in ("parent", "leaf_id", "source_id"):
            trees[col] = -1
        pair_rows = []
        for j in range(stop-start):
            payload = zlib.decompress(packed[start+j])
            records[j] = np.frombuffer(payload, typ, 1)[0]
            n_nodes = int(records[j]["belle2_fei"]["n_nodes"])
            n = int(records[j]["particle_mask"].sum())
            n_pairs = n * (n - 1) // 2 if records[j]["grafei_status"] == 1 else 0
            offset = typ.itemsize + n_nodes * NODE.itemsize
            if not 0 <= n_nodes <= node_cap or len(payload) != offset + n_pairs * 7 * 4:
                raise ValueError("Invalid FEI tree or graFEI pair count in shuffled record")
            trees[j, :n_nodes] = np.frombuffer(payload, NODE, count=n_nodes, offset=typ.itemsize)
            pair_rows.append(np.frombuffer(payload, dtype="<f4", offset=offset).reshape(n_pairs, 7))
        # Write complete adjacent rows and keep NaN padding for unused pairs.
        if any(len(scores) for scores in pair_rows):
            block = np.full((stop-start, *grafei.shape[1:]), np.nan, dtype=grafei.dtype)
            for j, scores in enumerate(pair_rows):
                block[j, :len(scores)] = scores
            grafei[dest] = block
        for name in typ.names:
            datasets[name][dest] = records[name]
        datasets["belle2_fei_nodes"][dest] = trees
        found += int(records["belle2_fei"]["has_candidate"].sum())
        evaluated += int((records["grafei_status"] == 1).sum())
    return found, evaluated


def output_split(task):
    path, batches, width, extended, node_cap, campaigns, n_classes = task
    if path.exists():
        with h5py.File(path, "r") as h:
            return split_stats(h)
    size = sum(batch[1] for batch in batches)
    tmp = path.with_suffix(".partial")
    with h5py.File(tmp, "w") as h:
        create_split(h, size, width, extended, node_cap, campaigns, n_classes)
        datasets = dict(h.items())
        typ = record_type(width, extended)
        base = found = evaluated = 0
        for i, (number, count, parts) in enumerate(batches, 1):
            packed = shuffled_batch(number, count, parts)
            n_fei, n_grafei = write_batch(datasets, base, packed, typ, node_cap)
            del packed
            found += n_fei
            evaluated += n_grafei
            base += count
            if i % 10 == 0:
                print(f"{path.parent.name}: wrote {base:,}/{size:,} events", flush=True)
        h.attrs.update(unknown_b_sides=0, fei_found=found, grafei_evaluated=evaluated,
                       recognized_sides_per_event=[0, 0, size])
        stats = split_stats(h)
    os.replace(tmp, path)
    return stats


def parallel(fn, tasks, workers, label):
    results = []
    if not tasks:
        return results
    pool = ProcessPoolExecutor(min(workers, len(tasks))) if workers > 1 else None
    try:
        stream = pool.map(fn, tasks) if pool else map(fn, tasks)
        for i, result in enumerate(stream, 1):
            results.append(result)
            if i == 1 or i % 10 == 0 or i == len(tasks):
                print(f"{label} {i}/{len(tasks)}", flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    return results


@contextmanager
def exclusive(work):
    work.mkdir(parents=True, exist_ok=True)
    with (work/"lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another preprocessor owns {work}") from exc
        yield


def run(args):
    out = Path(args.output).expanduser().resolve()
    if out.exists():
        raise ValueError(f"Output already exists: {out}. Use a new dataset directory.")
    work = out.with_name("." + out.name + ".preprocess")
    with exclusive(work):
        if out.exists():
            raise ValueError(f"Output already exists: {out}")
        print("Indexing production HDF5 files", flush=True)
        sources, keys, campaigns, config = discover(args.inputs, args.campaign, args.inclusive_only)
        if args.inclusive_only:
            print("Selected generic inclusive campaigns: " + ", ".join(campaigns), flush=True)
        width = config["leaves"]
        settings = dict(seed=args.seed, extended=args.extended, events_per_batch=args.events_per_batch,
                        sources=sources,
                        code=[sha(Path(__file__).with_name(f)) for f in
                              ("preprocess.py", "features.py", "labels.py", "decay_modes.json")])
        token = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        mark = work/"plan.sha256"
        if mark.exists() and mark.read_text().strip() != token:
            raise ValueError(f"Pending run {work} has different inputs or options. Choose a new output.")
        if not mark.exists():
            temp = work/"plan.tmp"
            temp.write_text(token)
            os.replace(temp, mark)
        rows, modes, flavors = resolve_modes(work, sources, keys, args.workers)
        n_classes = len(rows)
        n_events = sum(map(len, keys))
        print(f"{len(sources)} inputs, {n_events:,} events, {n_classes:,} classification IDs", flush=True)
        dest = work/"dataset"
        for split in SPLITS:
            (dest/split).mkdir(parents=True, exist_ok=True)
        routes, outputs = split_plan(keys, args.seed, args.events_per_batch)
        pieces = list(zip(sources, keys, routes, modes, flavors))
        groups = [(work/f"map-{i//16:05d}.zip", pieces[i:i+16], width, args.extended)
                  for i in range(0, len(pieces), 16)]
        stats = parallel(map_group, groups, args.workers, "Converted source groups")
        node_cap = max(1, max(x["max_nodes"] for x in stats))
        providers = defaultdict(list)
        for info, group in zip(stats, groups):
            for n in info["outputs"]:
                providers[n].append(group[0])
        batches = {s: [] for s in SPLITS}
        for number, (split, size) in enumerate(outputs):
            batches[split].append((number, size, providers[number]))
        writers = [(dest/split/"events.h5", batches[split], width, args.extended,
                    node_cap, campaigns, n_classes) for split in SPLITS]
        counts = parallel(output_split, writers, args.workers, "Wrote train/val/test files")
        summary = dict(config=config, seed=args.seed, extended=args.extended,
                       fei_node_width=node_cap,
                       lca_id_to_native_and_species=LCA_VOCAB if args.extended else list(enumerate(NATIVE_NAMES)))
        freq = {s: result[2] for s, result in zip(SPLITS, counts)}
        split_events = {s: sum(batch[1] for batch in batches[s]) for s in SPLITS}
        for split in SPLITS:
            if not np.all(freq[split].sum(axis=1) == split_events[split]):
                raise ValueError(f"Incomplete classification targets in {split}")
        # The training histogram records which valid IDs actually have training examples.
        train_counts = freq["train"].sum(axis=0)
        summary.update(schema=SCHEMA, features=FEATURES, global_features=GLOBALS,
                       global_physical_units=GLOBAL_UNITS, global_scale_divisors=GLOBAL_DIVISORS.astype(int).tolist(),
                       global_scope=GLOBAL_SCOPE, global_definition=GLOBAL_DEFINITION,
                       source_shards=len(sources), campaigns=campaigns, split_events=split_events,
                       pid_order="generator B-side order", n_reference_classes=REFERENCE_CLASSES,
                       n_classes=n_classes, unknown_b_sides=0, events_with_0_1_2_known_modes=[0, 0, n_events],
                       b_sides_in_added_classes=sum(int(v[:, REFERENCE_CLASSES:].sum()) for v in freq.values()),
                       classes_observed_in_training=int(np.count_nonzero(train_counts)),
                       fei_found=sum(row[0] for row in counts), grafei_evaluated=sum(row[1] for row in counts),
                       input_fingerprint=token)
        catalogue = dict(REFERENCE, classes=rows, counts_by_side={s:v.tolist() for s,v in freq.items()})
        (dest/CATALOG.name).write_text(json.dumps(catalogue, separators=(",", ":"))+"\n")
        (dest/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        os.rename(dest, out)
    shutil.rmtree(work)
    print(f"{out}  {split_events}  {n_classes} classes, all {2*n_events:,} B sides labeled", flush=True)


def copy_dataset(source, target, base):
    """Stream rows in bounded blocks, including fill values from sparse input shards."""
    if source.id.get_storage_size() == 0:
        # The caller checks that source and destination have identical fill values.
        return
    row_bytes = int(np.prod(source.shape[1:], dtype=np.int64)) * source.dtype.itemsize
    block = max(1, min(65536, (8 * 1024**2) // max(1, row_bytes)))
    for start in range(0, len(source), block):
        stop = min(len(source), start + block)
        target[base + start:base + stop] = source[start:stop]


def merge_split(task):
    src, dest, split, summary = task
    size = summary["split_events"][split]
    folder = src/split
    if not folder.is_dir():
        raise ValueError(f"Missing split directory: {folder}")
    parts = sorted(folder.glob("*.h5"), key=lambda p: (len(p.name), p.name))
    expected = [f"part-{i:05d}.h5" for i in range(len(parts))]
    if parts != [folder/"events.h5"] and [p.name for p in parts] != expected:
        raise ValueError(f"Expected one events.h5 or consecutive part-*.h5 shards starting at part-00000.h5 in {folder}")
    (dest/split).mkdir()
    with h5py.File(dest/split/"events.h5", "w") as out:
        create_split(out, size, summary["config"]["leaves"], summary["extended"],
                     summary["fei_node_width"], summary["campaigns"], summary["n_classes"])
        datasets = dict(out.items())
        base = found = evaluated = 0
        for i, path in enumerate(parts, 1):
            with h5py.File(path, "r") as part:
                n = len(part["event_key"])
                if base + n > size or set(part.keys()) != set(datasets):
                    raise ValueError(f"Inconsistent event count or datasets in {path}")
                for key, value in out.attrs.items():
                    if key not in part.attrs or not np.array_equal(value, part.attrs[key]):
                        raise ValueError(f"Incompatible file attribute {key} in {path}")
                for name, target in datasets.items():
                    ds = part[name]
                    if (ds.shape != (n, *target.shape[1:]) or ds.dtype != target.dtype
                            or ds.attrs.keys() != target.attrs.keys()
                            or any(not np.array_equal(ds.attrs[k], target.attrs[k]) for k in ds.attrs)
                            or np.asarray(ds.fillvalue).tobytes() != np.asarray(target.fillvalue).tobytes()):
                        raise ValueError(f"Incompatible {name} in {path}")
                    copy_dataset(ds, target, base)
                if (part.attrs["unknown_b_sides"] != 0
                        or not np.array_equal(part.attrs["recognized_sides_per_event"], [0, 0, n])):
                    raise ValueError(f"Incomplete decay labels in {path}")
                found += int(part.attrs["fei_found"])
                evaluated += int(part.attrs["grafei_evaluated"])
                base += n
            if i % 10 == 0:
                print(f"{split}: merged {i}/{len(parts)} shards, {base:,}/{size:,} events", flush=True)
        if base != size:
            raise ValueError(f"{folder} contains {base} events, expected {size} from summary.json")
        out.attrs.update(unknown_b_sides=0, fei_found=found, grafei_evaluated=evaluated,
                         recognized_sides_per_event=[0, 0, size])
        return split_stats(out)


def merge_cli(argv):
    parser = argparse.ArgumentParser(description="Rewrite each preprocessed split as one contiguous, uncompressed HDF5 file, preserving row order.")
    parser.add_argument("input", type=Path, help="Dataset with summary.json and either part-*.h5 or events.h5 per split")
    parser.add_argument("--output", type=Path, required=True, help="New dataset directory")
    parser.add_argument("--workers", type=int, default=1, help="Splits to copy in parallel (at most three)")
    args = parser.parse_args(argv)
    src, out = args.input.expanduser().resolve(), args.output.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if out.exists():
        parser.error(f"Output already exists: {out}. Use a new dataset directory.")
    summary = json.loads((src/"summary.json").read_text())
    catalogue = json.loads((src/CATALOG.name).read_text())
    if summary.get("schema") != SCHEMA or len(catalogue["classes"]) != summary["n_classes"]:
        raise ValueError(f"Incompatible dataset summary or decay catalogue in {src}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.merge-") as tmp:
        dest = Path(tmp)/"dataset"
        dest.mkdir()
        tasks = [(src, dest, split, summary) for split in SPLITS]
        counts = parallel(merge_split, tasks, args.workers, "Merged train/val/test files")
        for split, (_, _, hist) in zip(SPLITS, counts):
            if not np.array_equal(hist, catalogue["counts_by_side"][split]):
                raise ValueError(f"{split} decay labels disagree with {CATALOG.name}")
        if (sum(row[0] for row in counts) != summary["fei_found"]
                or sum(row[1] for row in counts) != summary["grafei_evaluated"]):
            raise ValueError("FEI or graFEI event totals disagree with summary.json")
        for name in ("summary.json", CATALOG.name):
            shutil.copyfile(src/name, dest/name)
        os.rename(dest, out)
    print(f"{out}  {summary['split_events']}", flush=True)


def plot_globals_cli(argv):
    parser = argparse.ArgumentParser(description="Histogram all eight selected-particle globals in stored units.")
    parser.add_argument("input", type=Path, help="Converted dataset directory, split directory, or shard")
    parser.add_argument("--output", required=True, type=Path, help="Histogram figure, e.g. globals.pdf")
    args = parser.parse_args(argv)
    src = args.input
    if src.is_file():
        paths = [src]
    else:
        paths = sorted(p for split in SPLITS for p in (src / split).glob("*.h5")) or sorted(src.glob("*.h5"))
    if not paths:
        parser.error(f"No preprocessed HDF5 shards in {src}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(paths[0], "r") as h:
        names, divisors, units = read_global_layout(h["global"])

    def blocks():
        for path in paths:
            with h5py.File(path, "r") as h:
                data = h["global"]
                read_global_layout(data)
                for start in range(0, len(data), 32768):
                    yield data[start:start + 32768]

    low, high = np.full(len(names), np.inf), np.full(len(names), -np.inf)
    entries = 0
    for block in blocks():
        entries += len(block)
        for i, column in enumerate(block.T):
            finite = column[np.isfinite(column)]
            if finite.size:
                low[i] = min(low[i], finite.min())
                high[i] = max(high[i], finite.max())
    if entries == 0:
        raise ValueError("No events to plot")
    edges = []
    for name, lo, hi, divisor in zip(names, low, high, divisors):
        if not np.isfinite(lo):
            lo, hi = 0., 1.
        if name in ("n_charged", "n_photons"):
            edges.append((np.arange(round(lo * divisor), round(hi * divisor) + 2) - 0.5) / divisor)
        else:
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
            edges.append(np.linspace(lo, hi, min(61, max(7, int(np.sqrt(entries)) + 1))))
    counts = [np.zeros(len(e) - 1, dtype=np.int64) for e in edges]
    for block in blocks():
        for i, column in enumerate(block.T):
            counts[i] += np.histogram(column[np.isfinite(column)], bins=edges[i])[0]

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), constrained_layout=True)
    for ax, name, unit, divisor, hist, bins in zip(axes.flat, names, units, divisors, counts, edges):
        ax.stairs(hist, bins, fill=True, color="#296895", alpha=0.85)
        denominator = f"{divisor:g} {unit}" if divisor != 1 else unit
        ax.set(xlabel=f"{name} / ({denominator})", ylabel="Events", ylim=(0, None))
    fig.suptitle(f"Selected reconstructed particles · {entries:,} events")
    fig.savefig(args.output)
    plt.close(fig)


def main():
    if sys.argv[1:2] == ["merge"]:
        merge_cli(sys.argv[2:])
        return
    if sys.argv[1:2] == ["plot-globals"]:
        plot_globals_cli(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Existing processed shards: preprocess.py merge DATASET --output NEW_DATASET. "
                                            "Plot globals: preprocess.py plot-globals DATASET --output globals.pdf")
    parser.add_argument("inputs", nargs="+", help="Production directories or explicit events.h5 files")
    parser.add_argument("--output", required=True, help="New dataset directory containing train/val/test")
    parser.add_argument("--extended", action="store_true", help="Refine LCA truth and retain native truth")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--campaign", help="Select one campaign by its production name")
    parser.add_argument("--inclusive-only", action="store_true",
                        help="Select completed generic inclusive B-pair runs, excluding forced decays and smoke runs")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes on this node")
    parser.add_argument("--events-per-batch", "--events-per-file", type=int,
                        default=8192, help="Internal shuffle batch size (default 8192). Each split has one events.h5.")
    args = parser.parse_args()
    if min(args.workers, args.events_per_batch) < 1 or args.seed < 0:
        parser.error("workers and events-per-batch must be positive and seed must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()


