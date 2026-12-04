# Belle II generic B-pair production on Perlmutter

The production targets the generation of both neutral and charged B hadrons. The event generator, Geant4 detector simulation, digitization, reconstruction, hadronic FEI, graFEI truth processing and trained graFEI inference run inside the selected Belle II release. HDF5 packing runs in the host Python environment.

## Full detector simulation

The simulation worker feeds selected EvtGen events into the pinned release's standard `add_simulation` path with all detector components enabled. The path builds detector geometry from the conditions database, transports particles with Geant4 `FullSim`, runs the detector digitizers and trigger simulation, and passes the results to standard reconstruction. The pixel digitizer follows the release's run-dependent region-of-interest configuration.

To run the detector through mDST independently of FEI, submit the following from the package directory after making the configured Shifter image available. Shifter is a Docker wrapper that often used to run docker containers across HPS systems.

```bash
python production.py submit --smoke --simulation-only
```

The smoke sample contains one accepted charged-pair and one accepted neutral-pair event in separate shards. Use `python production.py validate --smoke --simulation-only` to inspect the saved reports, including shard directories. A later `run --smoke` or `submit --smoke` consumes those same checkpoints for FEI and HDF5 export. Omit `--smoke` for the 200-event pilot.

The pilot sets `save_detector_response: true`. Each published `simulation/` directory contains:

| File | Contents |
|---|---|
| `detector_response.root` | One ROOT event per accepted B pair before offline reconstruction, with EventMetaData, MCParticles, Geant4 simulated hits and digitized responses for PXD, SVD, CDC, TOP, ARICH, ECL and KLM. |
| `mdst.root` | The reconstructed MC mDST, used by FEI and the graFEI training export. |
| `generator.jsonl.gz` | The generator decay record before Geant4 transport. |
| `generation.json` | Generated and accepted counts, conditions metadata, actual per-module event calls, per-collection hit/digit and reco totals, and resource measurements. |

The worker requires one `FullSim` call and one digitization call per subsystem per accepted event, summing mutually exclusive PXD branches. It reopens the detector ROOT file and compares its event IDs and all 14 hit/digit collection sizes to the in-memory counts event by event. It also reads back track and cluster collections from the mDST. A detector can legitimately record zero hits in an event. A missing branch or skipped transport fails the shard. For larger production, `save_detector_response: false` saves disk space while running the same transport, digitization and reconstruction.

## Run

Unpack the archive on shared storage. Use a host Python environment with Python 3.9+, PyYAML, NumPy and h5py, visible on every node. The workers use the absolute path to that interpreter. The example account is running on the Perlmutter SUpercomputer. Edit the account, scratch location or image in `pilot.yaml` if needed. The proposed image is **Belle II's EL9 OS image**. The release itself comes from CVMFS. The image tag is configurable so that a site-cached dated tag can be used.

```bash
cd belle2_production
python production.py plan
#If you prefer to use the container directly, pull it instead of using shifter
shifterimg pull docker:belle2/belle2-base-el9:latest
python production.py allocate
```

The last command prints the interactive allocation request for the current configuration. On the Perlmutter Supercomputer run:

```bash
salloc -C cpu -A mXXX -q interactive -N 2 --ntasks-per-node=2 --cpus-per-task=1 \
  -t 02:00:00 --image=docker:belle2/belle2-base-el9:latest --module=cvmfs -L cvmfs
python production.py check
python production.py run --smoke
python production.py run
```

For a queued batch job, use the following from the login node. The submitter passes the image and CVMFS module to `sbatch`. Each entry point launches its own `srun` workers.

```bash
python production.py submit --smoke
python production.py submit
```

The smoke and pilot campaigns have independent seeds and output directories. Running just the full pilot is also supported. `python production.py validate` verifies completed pilot shards from the host after the allocation ends. Pass an alternate YAML file after any action, for example `python production.py run detector.yaml`. Keep the source directory available at the same absolute path across the allocation.

## Local run without CVMFS

On Ubuntu 24.04 x86-64, install the official binary releases in a writable directory. The example uses the same full release and externals as the pilot.

```bash
sw="$PWD/belle2-sw"
mkdir -p "$sw"/{externals,releases}
git clone https://github.com/belle2/tools "$sw/tools"
git clone https://github.com/belle2/versioning "$sw/versioning"
export VO_BELLE2_SW_DIR="$sw" BELLE2_NO_TOOLS_CHECK=1
source "$sw/tools/b2setup" ""
b2install-externals --binary v02-04-03 ubuntu2404
b2install-release --binary release-11-00-00 ubuntu2404
source "$sw/tools/b2setup" release-11-00-00
```

From the production directory, point `PSCRATCH` at local disk or edit `output` in the YAML. Use a Python interpreter with PyYAML, NumPy and h5py for the driver. The worker obtains `basf2` and its analysis Python from the loaded release.

```bash
export PSCRATCH="$PWD/output"
export BELLE2_CONDB_METADATA=https://belle2db.sdcc.bnl.gov/b2s/rest/
python3 production.py run pilot.yaml --local --smoke --simulation-only
python3 production.py run pilot.yaml --local --smoke
python3 production.py validate pilot.yaml --local --smoke
```

A local Belle II conditions snapshot can also be used. Set `BELLE2_CONDB_METADATA` to the absolute path to its SQLite file and `BELLE2_CONDB_PAYLOADS` to the directory containing the checksum-prefix subdirectories. Use `--local` on all local actions to select the same checkpoints. Slurm submissions still launch their workers inside Shifter.

## Physics configuration

- EvtGen generates inclusive charged or mixed neutral pairs at the Upsilon(4S), with neutral mixing enabled. The pilot applies `selection: double_hadronic` to generator truth before detector simulation. Use `selection: inclusive` to retain all generated B-pair decays.
- A B qualifies when its prompt products contain a hadron or hadronizing parton and no prompt charged lepton or neutrino. The classifier follows B copies and explicit W/Z propagators and stops at intermediate hadrons. It accepts a hadronic B with subsequent semileptonic charm decay, a charmonium decaying to leptons, or a radiative decay with a hadronic system. A pure diphoton B fails. Both primary-decay and descendant-neutrino flags are saved for each B.
- `release-11-00-00`, experiment 1004, run 1 request the public full release and the run-independent Run 2 detector configuration. Simulation uses the release's default conditions with any explicitly configured production tags prepended. FEI uses the MC16ri weight prefix from that release's official skim. The analysis global tag is resolved once per campaign and cached. For offline conditions access, set a known compatible analysis global tag and configure the Belle II conditions mirror in your environment.
- The pilot has no additional beam-background sample. Supply compatible Run 2 simulated background hit files with `background.mode: mixing`, or compatible background digit files with `mode: overlay`. Each pattern must resolve to files on shared storage. The framework's experiment consistency checks stay enabled. No claim of matching a specific data-taking run or instantaneous background rate is implied by experiment 1004.
- The released graFEI particle selection uses PID priors and track-quality cuts on charged candidates and its tight photon selection with the MC15ri photon-classifier payloads. Those payload names are retained to reproduce the release's training recipe, independently of the FEI B-tag weight prefix. We save the graFEI example's event multiplicity selection as a flag so it can be reproduced while retaining all accepted B pairs.

## Choosing the inputs

| YAML setting | Model inputs | Relation to the graFEI target |
|---|---|---|
| `analysis.object_level: particles` | One row per selected graFEI electron, muon, pion, kaon, proton or photon, including charge conjugates. Four-momentum uses the assigned mass hypothesis. Inputs include PID and species-appropriate track or shower quantities. | Particle rows are already in reconstructed LCAS order. |
| `analysis.object_level: tracks_clusters` | All mDST tracks and ECL clusters, including clusters associated with tracks. Tracks have fit availability, momentum, mass hypothesis, charge and fit information. Clusters have energy, direction, timing, and shower information. | `leaf_map` gives the track or cluster source of each graFEI leaf. Detector-to-MC and track–cluster relations include weights. The standard graFEI matrix still supervises its selected leaves. |

Detector inputs are reconstructed detector objects. This mode does not write individual wire hits or calorimeter crystals. For an association-learning task, treat `track_cluster`, `detector_mc`, `leaf_map` truth fields, all generator fields and FEI matching fields as targets. Avoid summing every cluster and track as visible energy because a charged particle can contribute to both. The graFEI list index also has a species-dependent order. Jointly permute leaves and both LCAS axes during training if the task predicts particle identity.

Changing only the object level creates another analysis output from the same accepted mDST. After copying the YAML and changing that field, run either mode with the same `output` and campaign settings.

## Fixed-shape HDF5 training data

Every `events.h5` uses schema `belle2-decays-v2`. Read the `training/` group for batching. All shards and both input modes use the same YAML capacities. Only the event count can vary. Compound object tables store named features. Detector mode adds its track, cluster and relation tensors. The shared targets have identical axes in both modes.

| Dataset under `training/` | Default shape | Contents |
|---|---|---|
| `reco_lcas` | `(N, 64, 64)` | Ground-truth lowest-common-ancestor stage for pairs of selected reconstructed leaves. Use this target to train on reconstructed inputs. |
| `grafei_lcas` | `(N, 64, 64)` | Predicted stage from the public trained Upsilon(4S) graFEI example model, in exactly the same leaf order as `reco_lcas`. |
| `truth_lcas` | `(N, 64, 64)` | Ground-truth stage between final-state leaves of the native graFEI truth tree built from mDST MC particles. Both axes follow `truth_leaf_ids`, which can have a different row order and multiplicity from the reconstructed leaves. |
| `grafei_edge_prob` | `(N, 64, 64, 7)` | Softmax probabilities for stage classes 0 through 6 for each off-diagonal pair. Class 0 is a real class. |
| `grafei_mass`, `grafei_mass_prob`, `grafei_sig_side` | `(N, 64)`, `(N, 64, 7)`, `(N, 64)` | Native predicted mass class, seven mass probabilities, and native signal-side assignment. An unassigned side is −1. |
| `grafei_event` | `(N,)` | Inference status, native confidence summaries, `validTree`, `goodEvent`, per-species counts before/after inference and unmatched counts. |
| `fei_candidates`, `fei_nodes` | `(N, 128)`, `(N, 2048)` | Hadronic FEI candidates with scores and complete daughter trees for retained candidates. |
| `events`, `counts`, `mask/<name>` | `(N,)`, `(N,)`, `(N, capacity)` | Event information, original object counts, and masks for the retained rows of each table. |

The `analysis.truncation` mapping in `pilot.yaml` fixes all object capacities in advance. Its defaults are 64 reconstructed or truth leaves, 256 generator particles, 512 mDST MC particles, 64 tracks, 128 ECL clusters, 256 track–cluster relations, 512 detector–MC relations, 128 FEI candidates and 2,048 FEI nodes. Both B-side tables have width two. The writer keeps a prefix in native order on each particle axis and slices both LCA axes together. It keeps whole FEI candidate trees, drops detector relations with truncated endpoints, and sets clipped dense indices to −1. In the particle view, detector source IDs refer to the original mDST. The `in_truth_lcas` flag refers to the full truth tree. Compare `counts[name]` with the sum of `mask/name` to measure truncation. Original decay graphs, full truth targets, and all FEI candidates remain accessible in the ragged tables at the file root.

The worker evaluates the published graFEI weights on the complete reconstructed candidate before export truncation. It uses the example's event selection of fewer than 20 selected tracks and fewer than 20 selected photons. Event status is 1 for evaluated, 0 for fewer than two leaves and 2 for events outside that multiplicity selection. All three statuses retain their truth targets and FEI output. An inclusive B-pair sample has no designated exclusive signal-side decay. Use `validTree` to test the graph topology. The native `goodEvent` and signal-side fields depend on the signal-side decay hypothesis. Missing prediction labels and all padded matrix entries are −2. Reco and predicted diagonals are −1 on evaluated leaves, the truth diagonal is 0, and unused probabilities are NaN. Ignore self-pairs when training or scoring.

The pinned example configuration and weights come from `analysis_tools_light-2403-persian`. The workflow verifies both conditions payload checksums and records them in HDF5 provenance. It searches local conditions payloads and CVMFS, then its cache. On Perlmutter, set `BELLE2_GRAFEI_CACHE` to a shared directory before launching workers. Run `python production.py check` to load the dependencies and verify the cached files. The validation bundle also includes a manifest for downloading the exact payloads before a compute-node run.

## Shard contents

Each shard directory contains a `simulation/` checkpoint with `mdst.root`, pre-Geant generator truth and production statistics. Each completed analysis directory contains `events.h5`, `grafei_reference.root`, configuration, a log and a summary. HDF5 group names and data fields are defined in `dataset.py`. Each ragged table stores `data` and an `offsets` vector of length number-of-events plus one. Rows, parent references and source IDs are local to the event. Momenta and energies are in GeV, positions in cm, and angles in radians. NaN indicates unavailable floating-point features.

| HDF5 group | Meaning |
|---|---|
| `events` | Experiment/run/event, charged and photon counts, graFEI multiplicity flag. Beam, selected visible and missing four-vectors in lab and CM, missing mass squared and CM missing momentum. The `inclusive_*` quantities use basf2's separate standard event-kinematics lists. The neutrino sums are generator-truth information from the persisted MC record. |
| `generator`, `truth`, `gen_to_truth` | Pre-Geant event graph, full persisted mDST MC graph including retained transport secondaries, and generator-to-mDST row map. A map value of -1 marks a generator node without an mDST counterpart, for example a daughter of a long-lived particle that interacts before its planned decay. The complete EvtGen branches remain in `generator`. Geant4 can change the momentum of a mapped particle. Each node has signed PDG, mother, status, primary flag, B side, mass, four-momentum, charge and vertex information. Inverting `mother` recovers daughter lists. The Upsilon and particles outside either B have side -1. |
| `gen_b_sides`, `b_sides` | The two B roots and selection flags in generator and mDST index spaces. Side is an event-local ordering, including for neutral mixing. |
| `particles` or `tracks` and `clusters` | Input representation selected in YAML. Detector mode also includes `track_cluster` and `detector_mc`. Track energy uses the stored fit hypothesis. A cluster has a measured energy and direction, with photon energy available when it supports the photon hypothesis. |
| `truth_leaf_ids`, `truth_lcas`, `leaf_map`, `reco_lcas` | Flattened row-major square stage matrices. The truth axis uses truth_leaf_ids in mDST index space. The reco axis uses leaf_map in both modes. Stages are 1 for pi0/J/psi, 2 for KS, 3 for D/Ds, 4 for D*/Ds*, 5 for B, 6 for Upsilon. The reco diagonal is -1, unmatched or secondary edges are zero, and repeated matches follow the native writer. The pinned loader uses truth index zero as its initial fallback before masking nonprimaries. The `in_truth_lcas` flag identifies absent truth leaves explicitly. Mass classes are 0 other, 1 electron, 2 muon, 3 pion, 4 kaon, 5 proton and 6 photon. |
| `fei_candidates`, `fei_nodes` | All candidates surviving native hadronic FEI, including their complete candidate trees. Store rank within each generic B list, signal probability, mode ID, Mbc, deltaE, truth-matching results, signed PDG, daughter kinematics and source indices. Root rows have parent -1. Track and ECL sources are 1 and 2. A candidate's daughter outside the graFEI selection keeps its original source type and ID with `leaf_id=-1`. Zero-candidate events stay in the sample. |

Read a target and prediction for one event directly from HDF5. The mask excludes padding and self-pairs. For scoring the baseline, also require a completed inference. Zero is a valid off-diagonal class.

```python
import h5py
import numpy as np

with h5py.File("events.h5") as h:
    t = h["training"]
    event = 0
    target = t["reco_lcas"][event]
    prediction = t["grafei_lcas"][event]
    leaves = t["mask/leaf_map"][event]
    pairs = leaves[:, None] & leaves[None, :] & (target >= 0)
    scored_pairs = np.triu(pairs, k=1) & (t["grafei_event"][event]["status"] == 1)
    correct = (prediction[scored_pairs] == target[scored_pairs]).sum()
```

## Validation and restart

Seeds and disjoint event-number ranges are assigned to shards before Slurm distributes them. The driver records the number generated to reach each accepted quota. Every stage writes into a private temporary directory on the shared output filesystem and publishes by rename after validation. A shard lock prevents overlapping submissions from duplicating the simulation. After a failed analysis, rerunning the command reuses the completed simulation. Logs in a failed stage's `*.partial-*` directory remain available. Changing sample sizes, physics configuration or simulation code selects a new simulation directory.

The simulation checks the mDST ROOT event count and MC branch before publishing. Analysis checks truth LCAS values and reco order against the pinned release's native writer event by event, then verifies the reco projection. Packing checks event IDs, generator-to-mDST ancestry and particle identity, LCAS dimensions, FEI links, detector links and missing-momentum closure. HDF5 output is reopened before publication. The summary reports FEI candidate and zero-tag event counts. Per-stage reports include wall time, CPU time and process peak RSS. Use a fresh production for throughput measurements since a resumed run can skip completed stages.

From the package directory, run `python3 -m unittest discover -s tests -v`. The native test loads the actual steering for both B-pair species when the pinned release is active. Other tests cover duplicate and reordered daughters, transport-altered kinematics, generator branches omitted from the mDST, both HDF5 modes and shard recovery.

The local validation used the Ubuntu 24.04 binaries for release-11-00-00, externals v02-04-03, the release simulation tag, and analysis_tools_light-2603-ina. It ran the two-event smoke sample and an independent 10 charged + 10 neutral sample without beam-background overlay. In the 20-event sample, 33 EvtGen trials yielded 20 accepted events. FullSim and all seven digitizers processed each event. The mDSTs contained 287 tracks and 581 ECL clusters. Hadronic FEI produced 359 candidates across 14 events. The trained graFEI model returned predicted stage matrices on all 20 events, with eight native valid trees. It also ran on both smoke events. The eight HDF5 shards across both campaigns and both export modes passed the shared-shape and cross-view checks. The validation bundle contains the generator records, detector-response ROOT files, mDSTs, native graFEI reference trees, both HDF5 views and logs. The Perlmutter Slurm/Shifter launch remains a site check.


## References

- [Belle II release documentation](https://software.belle2.org/) and [run-independent background conventions](https://software.belle2.org/development/sphinx/background/doc/index.html).
- [Pinned graFEI object selection](https://github.com/belle2/basf2/blob/release-11-00-00/analysis/scripts/grafei/scripts/create_training_files.py), [LCAS writer](https://github.com/belle2/basf2/blob/release-11-00-00/analysis/scripts/grafei/modules/LCASaverModule.py) and [reco projection](https://github.com/belle2/basf2/blob/release-11-00-00/analysis/scripts/grafei/model/geometric_datasets.py).
- [Public trained Upsilon model example](https://github.com/belle2/basf2/blob/release-11-00-00/analysis/examples/GraFEI/graFEI_ntupliser_Upsilon.py) and [graFEI output definitions](https://training.belle2.org/analysis/doc/GraFEI.html).
- [Pinned hadronic FEI configuration](https://github.com/belle2/basf2/blob/release-11-00-00/skim/scripts/skim/WGs/fei.py) and [Belle II OS images](https://github.com/belle2/docker-images).
- [NERSC Shifter](https://docs.nersc.gov/development/containers/shifter/how-to-use/) and [CVMFS](https://docs.nersc.gov/services/cvmfs/). Check that `/cvmfs/belle.cern.ch/tools/b2setup` is visible on every allocated node.
