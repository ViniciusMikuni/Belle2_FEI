"""Detector response and execution checks for Belle II release-11-00-00."""
from pathlib import Path

# Public StoreArray names in the pinned full release. CDC calls its digits CDCHits.
RESPONSE = {
    'PXD': ('PXDSimHits', 'PXDDigits'),
    'SVD': ('SVDSimHits', 'SVDShaperDigits'),
    'CDC': ('CDCSimHits', 'CDCHits'),
    'TOP': ('TOPSimHits', 'TOPDigits'),
    'ARICH': ('ARICHSimHits', 'ARICHDigits'),
    'ECL': ('ECLSimHits', 'ECLDigits'),
    'KLM': ('KLMSimHits', 'KLMDigits'),
}
COLLECTIONS = tuple(name for pair in RESPONSE.values() for name in pair)
TRANSPORT = ('FullSim', *(system + 'Digitizer' for system in RESPONSE))


def add_full_detector(path, background):
    """Delegate geometry, Geant4, trigger and all digitizers to the official steering."""
    from simulation import add_simulation
    add_simulation(path, components=None, bkgfiles=background['files'] or None,
                   bkgOverlay=background['mode'] == 'overlay')
    # PXD digitization has two mutually exclusive ROI paths in this release.
    modules = {name: [] for name in TRANSPORT}
    pending = [path]
    while pending:
        for module in pending.pop().modules():
            if module.type() in modules:
                modules[module.type()].append(module)
            if module.has_condition():
                pending.extend(module.get_all_condition_paths())
    missing = [name for name, values in modules.items() if not values]
    if missing or len(modules['FullSim']) != 1:
        raise RuntimeError(f'Invalid full detector path. Missing modules {missing}; FullSim instances {len(modules["FullSim"])}')
    return modules


def add_response_output(path, save, expected_events):
    import basf2 as b2
    from ROOT import Belle2

    class CountDetectorResponse(b2.Module):
        def initialize(self):
            self.arrays = {name: Belle2.PyStoreArray(name) for name in COLLECTIONS}
            for name, array in self.arrays.items():
                if not array.isRequired():
                    raise RuntimeError(f'Simulation did not register {name}')
            self.counts = {}

        def event(self):
            meta = Belle2.PyStoreObj('EventMetaData')
            key = (meta.getExperiment(), meta.getRun(), meta.getEvent())
            if key in self.counts or len(self.counts) == expected_events:
                raise RuntimeError(f'Unexpected event in detector response {key}')
            self.counts[key] = tuple(array.getEntries() for array in self.arrays.values())

    monitor = CountDetectorResponse()
    path.add_module(monitor)
    if save:
        path.add_module('RootOutput', outputFileName='detector_response.root',
                        branchNames=['MCParticles', *COLLECTIONS],
                        additionalDataDescription={'dataLevel':'detector_response'})
    return monitor


def read_counts(filename, arrays, expected_keys):
    """Reopen native ROOT collections and check every event, including empty arrays."""
    from ROOT import TFile
    f = TFile.Open(str(filename))
    if not f or f.IsZombie():
        raise RuntimeError(f'Cannot read {filename}')
    try:
        tree = f.Get('tree')
        if not tree or tree.GetEntries() != len(expected_keys):
            raise ValueError(f'Unexpected event count in {filename}')
        # Split EventMetaData fields have unqualified branch names (e.g. m_run).
        # Read the complete entry so its event key and collection sizes are populated.
        for name in ('EventMetaData', *arrays):
            if not tree.GetBranch(name):
                raise ValueError(f'Missing {name} in {filename}')
        records = {}
        for i in range(tree.GetEntries()):
            if tree.GetEntry(i) <= 0:
                raise ValueError(f'Cannot read {filename} entry {i}')
            meta = tree.EventMetaData
            key = (meta.getExperiment(), meta.getRun(), meta.getEvent())
            if key in records or key not in expected_keys:
                raise ValueError(f'Unexpected event ID {key} in {filename}')
            records[key] = tuple(int(getattr(tree, name).GetEntriesFast()) for name in arrays)
        return records
    finally:
        f.Close()


def complete_report(modules, monitor, job):
    import basf2 as b2
    counts = monitor.counts
    if len(counts) != job['target']:
        raise ValueError('Accepted event count differs from detector event count')
    calls = {name: sum(int(b2.statistics.get(m).calls(b2.statistics.EVENT)) for m in instances)
             for name, instances in modules.items()}
    report = dict(events=len(counts), event_calls=calls,
                  response_totals={name: sum(r[i] for r in counts.values())
                                   for i, name in enumerate(COLLECTIONS)})
    if job['save_detector_response']:
        disk = read_counts('detector_response.root', COLLECTIONS, counts)
        if disk != counts:
            raise ValueError('Persisted hit/digit counts disagree with the simulation DataStore')
    reco = ('Tracks', 'ECLClusters', 'KLMClusters')
    result = read_counts('mdst.root', reco, counts)
    report['reco_totals'] = {name: sum(r[i] for r in result.values()) for i,name in enumerate(reco)}
    return report


def verify_checkpoint(directory, job, report):
    audit = report.get('detector', {})
    n = job['target']
    if report.get('accepted') != n or audit.get('events') != n:
        raise ValueError(f'Missing verified detector events in {directory}')
    if audit.get('event_calls') != dict.fromkeys(TRANSPORT, n):
        raise ValueError(f'Geant4/digitizer call counts differ from the accepted quota in {directory}')
    for label, names in [('response_totals', COLLECTIONS), ('reco_totals', ('Tracks','ECLClusters','KLMClusters'))]:
        values = audit.get(label, {})
        if set(values) != set(names) or any(type(v) is not int or v < 0 for v in values.values()):
            raise ValueError(f'Invalid {label} in {directory}')
    outputs = ['mdst.root','generator.jsonl.gz']
    if job['save_detector_response']:
        outputs.append('detector_response.root')
    for filename in outputs:
        p = Path(directory) / filename
        if not p.is_file() or not p.stat().st_size:
            raise ValueError(f'Missing detector output {p}')
