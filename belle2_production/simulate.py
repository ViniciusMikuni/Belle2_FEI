"""basf2 steering. Executed by the campaign worker in an isolated shard directory."""
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import basf2 as b2
from ROOT import Belle2, TFile
from generators import add_evtgen_generator
from mdst import add_mdst_output
from reconstruction import add_reconstruction
from detector import add_full_detector, add_response_output, complete_report

from belle_objects import mc_snapshot

job = json.loads(Path("job.json").read_text())
target = job["target"]
b2.set_random_seed(job["seed"])
for tag in reversed(job["simulation_globaltags"]):
    b2.conditions.prepend_globaltag(tag)


class Select(b2.Module):
    def initialize(self):
        self.generated = self.accepted = 0
        self.truth = gzip.open("generator.jsonl.gz", "wt")

    def event(self):
        self.generated += 1
        _, _, flags, rows = mc_snapshot(job["sample"])
        keep = job["selection"] == "inclusive" or all(f[1] for f in flags)
        if keep:
            event = Belle2.PyStoreObj("EventMetaData").getEvent()
            self.truth.write(json.dumps([event, flags, rows]) + "\n")
            self.accepted += 1
        self.return_value(int(keep))

    def terminate(self):
        self.truth.close()
        Path("generation.json").write_text(json.dumps(dict(
            accepted=self.accepted, generated=self.generated, tags=[str(t) for t in b2.conditions.globaltags])))


select = Select()


class Quota(b2.Module):
    def event(self):
        self.return_value(int(select.accepted < target))


main = b2.create_path()
main.add_module("EventInfoSetter", expList=[job["experiment"]], runList=[job["run"]],
                evtNumList=[job["offset"] + job["budget"]], skipNEvents=job["offset"])
main.add_module(Quota()).if_value("=0", b2.create_path(), b2.AfterConditionPath.END)
add_evtgen_generator(main, finalstate=job["sample"], coherentMixing=True)
main.add_module(select).if_value("=0", b2.create_path(), b2.AfterConditionPath.END)
detector_modules = add_full_detector(main, job["background"])
response = add_response_output(main, job["save_detector_response"], target)
add_reconstruction(main)
add_mdst_output(main, mc=True, filename="mdst.root")
b2.process(main)
if select.accepted != target:
    raise RuntimeError(f"Trial budget exhausted: accepted {select.accepted}/{target} in {select.generated} trials")
checkpoint = TFile.Open("mdst.root")
if not checkpoint or checkpoint.IsZombie():
    raise RuntimeError("mDST checkpoint is unreadable")
tree = checkpoint.Get("tree")
if not tree or tree.GetEntries() != target or not tree.GetBranch("MCParticles"):
    raise RuntimeError("mDST checkpoint failed the event count or MCParticles branch check")
persistent = checkpoint.Get("persistent")
if not persistent or persistent.GetEntry(0) <= 0:
    raise RuntimeError("mDST persistent metadata missing")
metadata = persistent.FileMetaData
report_path = Path("generation.json")
report = json.loads(report_path.read_text())
report.update(mdst_globaltags=str(metadata.getDatabaseGlobalTag()), mdst_release=str(metadata.getRelease()))
checkpoint.Close()
report["detector"] = complete_report(detector_modules, response, job)
report_path.write_text(json.dumps(report))
print(b2.statistics)
