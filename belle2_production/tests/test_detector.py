"""Verify detector checkpoint requirements and auditing without generating physics events."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import detector


class DetectorTests(unittest.TestCase):
    def test_transport_and_conditional_pixel_paths(self):
        def path(*modules):
            return Mock(modules=Mock(return_value=list(modules)))
        def module(name, branches=()):
            return Mock(type=Mock(return_value=name),has_condition=Mock(return_value=bool(branches)),
                        get_all_condition_paths=Mock(return_value=branches))
        roi = module('ROIfindingConditionFromDB', [path(module('PXDDigitizer')), path(module('PXDDigitizer'))])
        mandatory = [module(name) for name in detector.TRANSPORT if name != 'PXDDigitizer']
        main = path(*mandatory, roi)
        native = Mock()
        with patch.dict(sys.modules, simulation=native):
            found = detector.add_full_detector(main, {'mode':'none','files':[]})
            native.add_simulation.assert_called_once_with(main, components=None,bkgfiles=None,bkgOverlay=False)
            self.assertEqual(set(found),set(detector.TRANSPORT))
            self.assertEqual(len(found['PXDDigitizer']),2)
            with self.assertRaisesRegex(RuntimeError,'FullSim'):
                detector.add_full_detector(path(*mandatory[1:],roi), {'mode':'none','files':[]})

    def test_checkpoint_validates_native_calls_and_files(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            job = dict(target=1,save_detector_response=True)
            counts = dict.fromkeys(detector.TRANSPORT,1)
            audit = dict(events=1,event_calls=counts,response_totals=dict.fromkeys(detector.COLLECTIONS,0),
                         reco_totals=dict.fromkeys(('Tracks','ECLClusters','KLMClusters'),0))
            report = json.loads(json.dumps(dict(accepted=1,detector=audit)))
            for name in ('mdst.root','generator.jsonl.gz'):
                (base/name).write_bytes(b'x')
            with self.assertRaisesRegex(ValueError,'detector_response.root'):
                detector.verify_checkpoint(base,job,report)
            detector.verify_checkpoint(base,dict(job,save_detector_response=False),report)
            (base/'detector_response.root').write_bytes(b'x')
            detector.verify_checkpoint(base,job,report)
            report['detector']['event_calls']['FullSim'] = 0
            with self.assertRaisesRegex(ValueError,'Geant4'):
                detector.verify_checkpoint(base,job,report)

    def test_reordered_root_entries_and_empty_collections(self):
        entries = [(1004,1,10),(1004,1,20)]
        hits = [0,13]
        tree = Mock()
        tree.GetEntries.return_value = 2
        def read(i):
            exp,run,event = entries[i]
            tree.EventMetaData = Mock(getExperiment=lambda:exp,getRun=lambda:run,getEvent=lambda:event)
            tree.CDCHits = Mock(GetEntriesFast=lambda:hits[i])
            return 1
        tree.GetEntry.side_effect = read
        f = Mock()
        f.IsZombie.return_value = False
        f.Get.return_value = tree
        root = Mock()
        root.TFile.Open.return_value = f
        with patch.dict(sys.modules,ROOT=root):
            expected = set(reversed(entries))
            self.assertEqual(detector.read_counts('fixture',('CDCHits',),expected),dict(zip(entries,[(0,),(13,)])))
            with self.assertRaisesRegex(ValueError,'Unexpected event ID'):
                detector.read_counts('fixture',('CDCHits',),{entries[0],(1004,1,99)})
            tree.GetBranch.side_effect = lambda n: n == 'EventMetaData'
            with self.assertRaisesRegex(ValueError,'Missing CDCHits'):
                detector.read_counts('fixture',('CDCHits',),expected)
        self.assertEqual(f.Close.call_count,3)
