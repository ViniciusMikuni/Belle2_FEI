"""Export the predictions from the public release-11-00-00 Upsilon graFEI model."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np
import torch
from grafei.modules.GraFEIModule import GraFEIModule
from grafei.modules.LCASaverModule import get_object_list
from ROOT import Belle2

from belle_objects import LEAF_LISTS, particle_list, source

# Official Upsilon example payloads in analysis_tools_light-2403-persian.
PAYLOADS = {
    'graFEIConfigFile_Upsreco_example': '2e4482193efeedfe12599c4a69b37675',
    'graFEIModelFile_Upsreco_example': '13b014a3f08f1f2f792fd043945bb95c',
}
CANDIDATE = 'Upsilon(4S):grafeiInput'


def payload(name):
    checksum = PAYLOADS[name]
    rel = Path(checksum[:2]) / f'{name}_r1.root'
    cache = Path(os.getenv('BELLE2_GRAFEI_CACHE', Path(tempfile.gettempdir())/'belle2-grafei'))
    roots = [Path(p) for p in os.getenv('BELLE2_CONDB_PAYLOADS','').split() if '://' not in p]
    roots += [Path('/cvmfs/belle.cern.ch/conditions'), cache]
    def verify(path):
        with path.open('rb') as stream:
            digest = hashlib.md5()
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        return digest.hexdigest() == checksum
    for root in roots:
        f = root / rel
        if f.is_file() and verify(f):
            return str(f)
    f = cache / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not f.is_file() or not verify(f):
            url = f'https://belle2db-files.sdcc.bnl.gov/dbstore/{name}/dbstore_{name}_rev_1.root'
            with tempfile.NamedTemporaryFile(dir=f.parent, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with urlopen(url, timeout=180) as response, temp.open('wb') as out:
                    shutil.copyfileobj(response, out)
                if not verify(temp):
                    raise ValueError(f'graFEI checksum mismatch for {name}')
                os.replace(temp, f)
            finally:
                temp.unlink(missing_ok=True)
    return str(f)


class Predictions(GraFEIModule):
    def __init__(self):
        config, weights = (payload(name) for name in PAYLOADS)
        super().__init__(CANDIDATE, cfg_path=config, param_file=weights, gpu=False)

    def initialize(self):
        super().initialize()
        if self.configs['model']['B_reco'] != 0:
            raise ValueError('Expected Upsilon graFEI weights')
        self.storeTrueInfo = False
        self.model.register_forward_hook(self.capture)

    def capture(self, module, args, outputs):
        node_logits, edge_logits, _ = outputs
        n = len(node_logits)
        indices = args[0].edge_index.cpu().numpy()
        node = torch.softmax(node_logits, dim=1).detach().cpu().numpy()
        edge = np.zeros((n, n, 7), dtype=np.float32)
        edge[indices[0], indices[1]] = torch.softmax(edge_logits, dim=1).detach().cpu().numpy()
        self.scores = node, edge

    def event(self):
        self.scores = None
        leaves = [p for name in LEAF_LISTS for p in particle_list(name)]
        n = len(leaves)
        charged = sum(source(p)[0] == 1 for p in leaves)
        self.result = {'status': 0 if n < 2 else 2}
        if n < 2 or charged >= 20 or n-charged >= 20:
            return
        candidates = particle_list(CANDIDATE)
        if len(candidates) != 1:
            raise ValueError(f'Expected one graFEI event candidate, found {len(candidates)}')
        super().event()
        candidate = candidates[0]
        daughters = get_object_list(candidate.getFinalStateDaughters())
        positions = {source(p): i for i, p in enumerate(daughters)}
        if len(positions) != n or self.scores is None:
            raise RuntimeError('graFEI leaf collection or forward pass is incomplete')
        order = [positions[source(p)] for p in leaves]
        node, edge = self.scores
        node, edge = node[order], edge[np.ix_(order, order)]
        masses = [int(daughters[j].getExtraInfo('graFEI_massHypothesis')) for j in order]
        sides = [int(daughters[j].getExtraInfo('graFEI_sigSide')) for j in order]
        np.testing.assert_array_equal(node.argmax(1), masses)
        labels = edge.argmax(2)
        np.fill_diagonal(labels, -1)
        # The native mean uses the winning probability on the lower triangle.
        np.testing.assert_allclose(edge.max(2)[np.tril_indices(n,-1)].mean(),
                                   candidate.getExtraInfo('graFEI_probEdgeMean'), rtol=1e-5)
        extra = {str(k): float(candidate.getExtraInfo(k)) for k in candidate.getExtraInfoNames()
                 if str(k).startswith('graFEI_')}
        self.result = dict(status=1, node=node.tolist(), edge=edge.tolist(), lca=labels.tolist(),
                           mass=masses, sig_side=sides, extra=extra)
