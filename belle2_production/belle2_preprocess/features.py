"""Experimentally measured inputs and reconstruction baselines."""
import numpy as np

PID = {11: 1, 13: 2, 211: 3, 321: 4, 2212: 5, 22: 6}
OPTIONAL = ["pid_e", "pid_mu", "pid_pi", "pid_K", "pid_p", "tanh_dz_cm", "tanh_dr_cm",
            "log1p_cluster_hits_over_log11", "asinh_cluster_time_over_10ns", "cluster_e9e21"]
FEATURES = ["eta", "phi", "log_pt_GeV", "log_E_GeV", "reco_pid", "charge",
            *OPTIONAL, *["valid_" + name for name in OPTIONAL]]
GLOBALS = ["missing_cm_px", "missing_cm_py", "missing_cm_pz", "missing_cm_E", "missing_m2",
           "visible_cm_E", "inclusive_missing_E_cm", "inclusive_missing_m2",
           "inclusive_missing_p_cm", "inclusive_visible_E_cm", "n_charged", "n_photons"]

FEI = np.dtype([("has_candidate", "?"), ("n_candidates", "<i4"), ("candidate_index", "<i4"),
                ("pdg", "<i4"), ("mode", "<i4"), ("signal_probability", "<f8"),
                ("mbc", "<f8"), ("delta_e", "<f8"), ("n_nodes", "<i4"),
                ("is_signal", "<f8"), ("mc_errors", "<f8")])
NODE = np.dtype([(n, "<i4") for n in ("parent", "pdg", "source", "source_id", "leaf_id")] +
                [(n, "<f8") for n in ("lab_px", "lab_py", "lab_pz", "lab_E")])
UID = np.dtype([("campaign_id", "<i4"), ("sample_id", "i1"), ("experiment", "<i4"),
                ("run", "<i4"), ("event", "<i4")])

def record_type(width, extended):
    fields = [("event_key", UID), ("data", "<f4", (width, len(FEATURES))),
              ("particle_mask", "?", (width,)), ("global", "<f4", (len(GLOBALS),)),
              ("pid", "<i4", (2,)), ("pid_valid", "?", (2,)), ("b_pdg_at_decay", "<i4", (2,)),
              ("leaf_b_side", "i1", (width,)),
              ("lca_labels", "i1", (width, width)), ("belle2_lca", "i1", (width, width)),
              ("grafei_status", "i1"), ("grafei_valid_tree", "i1"), ("belle2_fei", FEI)]
    if extended:
        fields.append(("lca_labels_native", "i1", (width, width)))
    return np.dtype(fields)


def features(p, mask):
    data = np.zeros((*mask.shape, len(FEATURES)), dtype="<f4")
    valid = p[mask]
    rows = np.zeros((len(valid), len(FEATURES)), dtype="<f4")
    pt = np.hypot(valid["lab_px"], valid["lab_py"])
    if np.any(pt <= 0) or np.any(valid["lab_E"] <= 0):
        raise ValueError("Nonpositive pT or energy for a selected particle")
    rows[:, 0] = np.arcsinh(valid["lab_pz"] / pt)
    rows[:, 1] = np.arctan2(valid["lab_py"], valid["lab_px"])
    rows[:, 2] = np.log(pt)
    rows[:, 3] = np.log(valid["lab_E"])
    rows[:, 4] = [PID[abs(int(code))] for code in valid["pdg"]]
    rows[:, 5] = valid["charge"]
    if not np.isfinite(rows[:, :6]).all():
        raise ValueError("Nonfinite particle kinematics")
    values = [valid[name] for name in OPTIONAL[:5]]
    with np.errstate(invalid="ignore", divide="ignore"):
        values.extend([np.tanh(valid["dz"]), np.tanh(valid["dr"]),
                       np.log1p(valid["cluster_hits"]) / np.log(11.),
                       np.arcsinh(valid["cluster_time"] / 10.), valid["cluster_e9e25"]])
    for j, value in enumerate(values):
        ok = np.isfinite(value) & (valid["source"] == (1 if j < 7 else 2))
        rows[ok, 6 + j] = value[ok]
        rows[:, 6 + len(values) + j] = ok
    data[mask] = rows
    return data


def best_fei(candidates, dataset, begin, end, n_visible):
    info = np.zeros((), FEI)
    info["n_candidates"] = len(candidates)
    info["candidate_index"] = info["mode"] = -1
    for col in ("signal_probability", "mbc", "delta_e", "is_signal", "mc_errors"):
        info[col] = np.nan
    score = candidates["signal_probability"]
    finite = np.flatnonzero(np.isfinite(score))
    if not len(finite):
        return info, np.empty(0, NODE)
    winner = int(finite[np.argmax(score[finite])])
    row = candidates[winner]
    root = int(row["root"])
    stop = int(candidates[winner+1]["root"]) if winner+1 < len(candidates) else end-begin
    if not 0 <= root < stop <= end-begin:
        raise ValueError("Invalid FEI candidate tree offsets")
    nodes = np.empty(stop-root, NODE)
    raw = dataset[begin+root:begin+stop]
    for field in NODE.names:
        nodes[field] = raw[field]
    if nodes["parent"][0] != -1 or np.any(nodes["parent"][1:] < root):
        raise ValueError("Invalid FEI parent in winning tree")
    nodes["parent"][1:] -= root
    if np.any(nodes["parent"][1:] >= np.arange(1, len(nodes))):
        raise ValueError("FEI parent follows daughter")
    nodes["leaf_id"][nodes["leaf_id"] >= n_visible] = -1
    info["has_candidate"] = True
    info["candidate_index"], info["pdg"], info["n_nodes"] = winner, nodes["pdg"][0], len(nodes)
    for col in ("mode", "signal_probability", "mbc", "delta_e", "is_signal", "mc_errors"):
        info[col] = row[col]
    return info, nodes
