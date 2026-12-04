#!/usr/bin/env python3
"""Run a YAML-defined exclusive decay alongside the original Belle II production.

Usage: python process_campaign.py run figure3.yaml [--smoke]
The campaign YAML specifies the decay, output root, conditions, analysis and Slurm settings.
Configured basf2 steering is frozen under the output root for workers and restarts.
"""
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
RUNTIME = (
    "production.py", "simulate.py", "physics.py", "belle_objects.py", "detector.py",
    "bootstrap.sh", "analyze.py", "dataset.py", "fixed.py", "grafei_predict.py",
    "grafei_reference.py", "runtime_check.py",
)


def check_generator(expected, target):
    """Audit the persisted pre-Geant4 event record before the shard is published."""
    counts = {int(pdg): Counter() for pdg in expected}
    allowed = {int(pdg): {tuple(sorted(v)) for v in variants} for pdg, variants in expected.items()}
    n_events = 0
    with gzip.open("generator.jsonl.gz", "rt") as stream:
        for line in stream:
            event, _, rows = json.loads(line)
            daughters = {}
            for index, row in enumerate(rows):
                if row[3] and row[1] in allowed:
                    daughters[index] = []
            for mother, pdg, status, primary, *_ in rows:
                if primary and mother in daughters and not (pdg == 22 and status & ((1 << 7) | (1 << 8))):
                    daughters[mother].append(pdg)
            parents = Counter(rows[i][1] for i in daughters)
            if any(parents[pdg] != 1 for pdg in allowed):
                raise ValueError(f"Event {event}: expected one of each configured parent, found {parents}")
            for idx, children in daughters.items():
                parent = rows[idx][1]
                children = tuple(sorted(children))
                if children not in allowed[parent]:
                    raise ValueError(f"Event {event}: unexpected daughters {children} of {parent}")
                counts[parent][str(children)] += 1
            n_events += 1
    if n_events != target:
        raise ValueError(f"Expected {target} generator records, read {n_events}")
    return counts


def specialize(source, old, new, name):
    # Fail explicitly if the installed steering API has changed.
    old, new = "\n" + old + "\n", "\n" + new + "\n"
    if source.count(old) != 1:
        raise ValueError(f"Expected one standard {name} call in the installed Belle II production workflow")
    return source.replace(old, new, 1)


def prepare(recipe_path):
    import yaml

    recipe_path = recipe_path.resolve()
    cfg = yaml.safe_load(recipe_path.read_text())
    card = cfg.pop("evtgen_decay")
    hypothesis = cfg.pop("grafei_signal", None)
    expected = {
        int(pdg): sorted(sorted(daughters) for daughters in variants)
        for pdg, variants in sorted(cfg.pop("verify_decays", {}).items(), key=lambda pair: int(pair[0]))
    }
    if not isinstance(card, str) or not card.strip() or card.strip().splitlines()[-1].strip() != "End":
        raise ValueError("evtgen_decay must contain a complete EvtGen card ending in End")
    if not cfg.get("campaign"):
        raise ValueError("Specify a campaign name for this set of generated events")
    if len(cfg.get("samples", {})) != 1 or set(cfg["samples"]) - {"charged", "mixed"}:
        raise ValueError("Specify the single B-pair species produced by this decay card in samples")
    if cfg["selection"] != "inclusive":
        raise ValueError("Use selection: inclusive to retain every generated signal event")
    # The original driver resolves relative background paths against its YAML location.
    # Preserve that meaning when the resolved config is materialized on shared scratch.
    cfg["background"] = dict(cfg["background"], files=[
        str(recipe_path.parent / os.path.expanduser(os.path.expandvars(p))) for p in cfg["background"]["files"]
    ])
    output = os.path.expandvars(str(cfg["output"]))
    if "$" in output:
        raise ValueError("Set the environment variables used by the output path")
    cfg["output"] = str(Path(output).expanduser().resolve())

    assets = {name: (ROOT / name).read_bytes() for name in RUNTIME}
    helper = Path(__file__).resolve().read_bytes()
    helper_digest = hashlib.sha256(helper).hexdigest()
    metadata = dict(evtgen_decay=card, verify_decays=expected)
    simulate = assets["simulate.py"].decode()
    setup = ('card = Path("signal.dec").resolve()\n'
             f'card.write_text({card!r})\n'
             'add_evtgen_generator(main, finalstate="signal", signaldecfile=str(card), coherentMixing=True)')
    simulate = specialize(simulate, 'add_evtgen_generator(main, finalstate=job["sample"], coherentMixing=True)',
                          setup, "EvtGen generator")
    # Stamp the generator recipe into the standard simulation hash and HDF5 provenance.
    simulate += (f'\n# Signal audit helper SHA-256: {helper_digest}\n'
                 'from process_campaign import check_generator\n'
                 f'signal_definition = {metadata!r}\n'
                 'parents = signal_definition["verify_decays"]\n'
                 'if parents:\n'
                 '    report["verified_decays"] = check_generator(parents, target)\n'
                 'report["signal_definition"] = signal_definition\n'
                 'report_path.write_text(json.dumps(report))\n')
    assets["simulate.py"] = simulate.encode()

    if hypothesis is not None:
        matrix, masses = hypothesis["lcas"], hypothesis["masses"]
        if not masses or len(matrix) != len(masses) or any(len(row) != len(masses) for row in matrix):
            raise ValueError("grafei_signal requires a square LCAS matrix and one mass per leaf")
        cfg["analysis"] = dict(cfg["analysis"], grafei_signal=hypothesis)
        original = "super().__init__(CANDIDATE, cfg_path=config, param_file=weights, gpu=False)"
        configured = ("super().__init__(CANDIDATE, cfg_path=config, param_file=weights, gpu=False, "
                      f"sig_side_lcas={matrix!r}, sig_side_masses={masses!r})")
        assets["grafei_predict.py"] = specialize(assets["grafei_predict.py"].decode(), "        " + original, "        " + configured,
                                                 "graFEI initialization").encode()
    assets["process_campaign.py"] = helper
    assets["campaign.yaml"] = yaml.safe_dump(cfg, sort_keys=True).encode()

    # New configurations are small. Publish each complete snapshot once, including
    # the baseline scripts, so queued workers cannot accidentally run different code.
    checksums = {name: hashlib.sha256(value).hexdigest() for name, value in assets.items()}
    key = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    cache = Path(cfg["output"]) / ".process-configs"
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / key
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.is_dir():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                bundle = Path(work) / "bundle"
                bundle.mkdir()
                for name, content in assets.items():
                    (bundle / name).write_bytes(content)
                bundle.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "validate", "check", "allocate", "submit"))
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--simulation-only", action="store_true")
    args = parser.parse_args()
    bundle = prepare(args.recipe)
    options = [key for key, value in (("--smoke", args.smoke), ("--local", args.local),
                                      ("--simulation-only", args.simulation_only)) if value]
    entry = str(bundle / "production.py")
    config = str(bundle / "campaign.yaml")
    if args.action in ("allocate", "submit"):
        if args.local:
            parser.error("--local requires run, validate or check")
        # Perlmutter mounts CVMFS with --module=cvmfs. Its Slurm rejected the
        # separate legacy cvmfs license request in the original pilot package.
        import production
        import yaml
        slurm = production.slurm_options(yaml.safe_load(Path(config).read_text()), args.action == "allocate")
        for i in range(len(slurm) - 1):
            if slurm[i:i + 2] == ["-L", "cvmfs"]:
                del slurm[i:i + 2]
                break
        if args.action == "allocate":
            print(shlex.join(["salloc", *slurm]))
        else:
            command = [sys.executable, entry, "run", config, *options]
            subprocess.run(["sbatch", *slurm, "--job-name=belle2-bb", "--wrap", shlex.join(command)], check=True)
        return
    os.execv(sys.executable, [sys.executable, entry, args.action, config, *options])


if __name__ == "__main__":
    main()


