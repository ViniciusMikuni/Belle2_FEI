"""Physics integration test. Runs when the pinned full Belle II release is loaded."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from detector import verify_checkpoint
from production import DEFAULT, ROOT, load, tasks


class FullSimIntegration(unittest.TestCase):
    @unittest.skipUnless(shutil.which('basf2') and os.getenv('BELLE2_RELEASE') == 'release-11-00-00',
                         'requires a loaded basf2 release-11-00-00 and its detector conditions')
    def test_charged_and_neutral_fullsim(self):
        cfg = load(DEFAULT, simulation_only=True)
        cfg['samples'] = {'charged': 1, 'mixed': 1}
        cfg['campaign'] += '-native-test'
        for job in tasks(cfg):
            with self.subTest(sample=job['sample']), tempfile.TemporaryDirectory() as work:
                directory = Path(work)
                (directory/'job.json').write_text(json.dumps(job))
                subprocess.run(['basf2', '--stats', '-p', '0', str(ROOT/'simulate.py')],
                               cwd=directory, check=True)
                report = json.loads((directory/'generation.json').read_text())
                verify_checkpoint(directory, job, report)
