Belle II full-simulation HDF5 to OmniLearned

Run preprocess.py on the particle-view events.h5 files from the Belle II production workflow. It merges events into shuffled train/, val/, and test/ shards, labels both B decays, and saves the FEI and graFEI baselines alongside the training targets.

Run on Perlmutter

Keep preprocess.py, features.py, labels.py, and the bundled decay_modes.json together in belle2_preprocess/. Conversion uses Python, NumPy and h5py on Linux. The reference catalogue corresponds to basf2 release-11-00-00. All event inputs come from the production HDF5 files.

If you need a CPU allocation, request one with:

salloc -A m3246 -C cpu -q interactive -N 1 -n 1 -c 32 -t 04:00:00

From the parent of belle2_preprocess/, start one coordinator in your allocation. This example writes a fresh dataset with extended LCA truth. Choose an output directory that does not already exist.

srun -N 1 -n 1 -c 32 --cpu-bind=cores python belle2_preprocess/preprocess.py \
  "$PSCRATCH/belle2/ups4s-inclusive-2m" \
  --campaign ups4s-inclusive-2m \
  --output "$PSCRATCH/omnilearned/belle2_extended_fresh" \
  --workers 16 --extended

For native graFEI truth, omit --extended and choose a different output directory. Positional inputs can be production directories or explicit events.h5 paths. The converter finds completed particle-view shards and filters by the campaign name stored in their headers. It checks for conflicting shards, overlapping event keys and inconsistent production settings.

The default seed is 42. The converter shuffles unique events into 80% train, 10% validation and 10% test, with integer rounding and stratification by charged or neutral B-pair sample. It shuffles rows within each split. The default shard size is 8,192 events. Use --seed and --events-per-file to change these values. Using the same inputs and seed gives the same event order for native and extended runs.

The coordinator reports progress as it indexes generator modes, converts groups of source files and writes output shards. Intermediate files occupy scratch space alongside the output. If an allocation ends before completion, rerun the same command with the same inputs and output path. It reuses completed work from that interrupted conversion. The final directory appears once all shards and metadata are ready.

Output files

The dataset contains train/part-*.h5, val/part-*.h5, test/part-*.h5, summary.json and decay_modes.json. The summary gives the selected campaigns, split sizes, feature order and scaling, class count, FEI coverage and graFEI coverage. The output catalogue gives the class mapping and counts by B side and split.

In the table, N is the number of events in one shard, L is the input leaf capacity (64 for this campaign), and T is the largest selected FEI tree across the production inputs, with a minimum of one. Every shard in the dataset has the same trailing dimensions.

HDF5 dataset

Shape

Type

Contents

data

(N,L,16)

float32

Reconstructed particle inputs in the order below

particle_mask

(N,L)

bool

True for each stored particle

global

(N,8)

float32

Selected-particle event observables in the order below

pid

(N,2)

int32

Immediate generated decay class on each B side

b_pdg_at_decay

(N,2)

int32

Signed B PDG after generator copies or neutral mixing, in pid order

leaf_b_side

(N,L)

int8

Generator side 0 or 1 for primary-matched particles, −1 otherwise

lca_labels

(N,L,L)

int8

Native truth by default, refined truth with --extended

lca_labels_native

(N,L,L)

int8

Original native truth, present with --extended

belle2_lca

(N,L,L)

int8

graFEI pair predictions from the production

grafei_status

(N,)

int8

1 for evaluated, 0 for fewer than two particles, 2 for failing the multiplicity selection

grafei_valid_tree

(N,)

int8

graFEI tree-validity result, −1 for unevaluated events

belle2_fei

(N,)

compound

Best hadronic B candidate and event-level candidate count

belle2_fei_nodes

(N,T)

compound

Nodes of the best candidate's decay tree

event_key

(N,)

compound

Campaign index, sample index, experiment, run, event. Shard attributes campaigns and samples decode the indices.

Particle features

Column

Field

Stored value

0–3

eta, phi, log_pt_GeV, log_E_GeV

Lab-frame pseudorapidity, azimuth in radians, natural log of transverse momentum in GeV/c, natural log of energy in GeV

4

reco_pid

Reconstructed hypothesis as an integer-valued feature. Electron 1, muon 2, pion 3, kaon 4, proton 5, photon 6. Padding uses 0.

5

charge

Reconstructed charge in units of the elementary charge

6–10

pid_e, pid_mu, pid_pi, pid_K, pid_p

Five continuous experimental PID scores for charged particles

11–12

tanh_dz_cm, tanh_dr_cm

Hyperbolic tangent of the longitudinal and unsigned transverse impact parameters in cm

13

log1p_cluster_hits_over_log11

Photon cluster hit count transformed as log(1 + hits) / log(11)

14

asinh_cluster_time_over_10ns

Photon cluster time transformed as asinh(time / 10 ns)

15

cluster_e9e21

Photon cluster shower-shape energy ratio E9/E21, read from the production field cluster_e9e25

Unavailable measurements and padded rows contain zeros. Use particle_mask to identify real particles. A real particle can have zero log pT. The features attribute on data records the column order as JSON.

Selected-particle event observables

Production selects charged electron, muon, pion, kaon and proton hypotheses using most-likely PID, track-quality, acceptance, momentum and impact-parameter cuts. Photons pass the tight photon selection plus the production energy, timing, fake-photon and beam-background cuts. All such selected particles contribute to the globals before the point cloud is truncated to L. The selection and sums use reconstructed quantities and do not depend on truth matching or FEI success.

The visible four-vector is the sum of the selected four-vectors. The missing four-vector is the beam four-vector minus that sum. Energy and momentum components use the collision center-of-mass frame. Missing mass squared retains its sign. Each stored number is the physical value in the listed unit divided by the indicated divisor.

Column

Field

Physical unit

Divisor

0

missing_cm_px

GeV/c

1

1

missing_cm_py

GeV/c

1

2

missing_cm_pz

GeV/c

1

3

missing_cm_E

GeV

1

4

missing_m2

GeV²/c⁴

10

5

visible_cm_E

GeV

10

6

n_charged

particles

10

7

n_photons

particles

10

For example, 13 selected photons give global[i, 7] = 1.3. Each shard records the column names and units as JSON in global.attrs["features"] and global.attrs["physical_units"]. The numeric array global.attrs["scale_divisors"] gives the factors for recovering physical values.

To plot all eight distributions in their stored units, use the optional Matplotlib command:

python belle2_preprocess/preprocess.py plot-globals \
  "$PSCRATCH/omnilearned/belle2_extended_fresh" --output globals.pdf

B decay labels

The two pid columns follow the generator B-side order. Each label describes the B species and the sorted signed PDGs of its immediate daughters. The converter follows B copies and mixing and removes photons explicitly flagged as FSR or PHOTOS. It folds charge conjugates when the daughters have a known conjugation rule. For an unknown conjugation rule it retains the signed decay as generated.

IDs 0–1824 use the release's B⁺ and B⁰ reference tables. If two entries have identical daughters, the first matching ID wins. Additional observed signatures are sorted across the entire input and assigned IDs starting at 1825. All sides have integer labels in [0, n_classes). Use summary.json for the classifier width and the dataset's decay_modes.json to interpret predictions. Added IDs depend on which signatures occur, so process all shards of a campaign in the same invocation to share a mapping across train, validation and test.

LCA and reconstruction baselines

The axes of each LCA matrix follow data. Particles lost to acceptance and undetected neutrinos have no row. Native class 0 is a valid unrelated pair. Ignore −1 on the diagonal and −2 for padded pairs in the loss and metrics. For graFEI comparisons, use evaluated events (grafei_status == 1) and valid off-diagonal pairs.

Extended truth distinguishes π⁰ from J/ψ, separates D and D* species and adds ρ(770), K*(892), ω, φ, η and η′. Charged and neutral members of the ρ and K* families share their respective species labels. Every extended class maps to a native stage. Read lca_labels.attrs["id_to_native_and_species"] to group model probabilities by native class for comparison with belle2_lca. The converter checks the projection against native truth.

FEI selects the single hadronic B candidate with the highest finite signal probability across the charged and neutral lists. Ties use the first candidate in production order. belle2_fei stores has_candidate, n_candidates, candidate_index, pdg, mode, signal_probability, mbc, delta_e, n_nodes, is_signal and mc_errors. For an event without a winner, has_candidate is false, n_nodes is zero, and the score is NaN. Use has_candidate to measure coverage and to select scored candidates.

For a winner, read belle2_fei_nodes[i, :n_nodes]. Each node stores its local parent, PDG, detector source and source ID, point-cloud leaf index and lab four-vector. The root has index 0 and parent −1. A leaf_id of −1 denotes a node without a stored input-particle index.

OmniLearned settings

Use the dataset directory name as dataset_name and its parent as the data root. Set check_remote=False, use_pid=True, pid_idx=4, use_add=True, num_add=11, clip_inputs=False and use_cond=True. The model receives four kinematic features, one reconstructed PID, eleven additional particle features and eight conditioning variables. The two B labels require a two-side classification objective. Generator labels, LCA targets and the FEI MC fields are for supervision or evaluation.