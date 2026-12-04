"""Per-node import and release checks inside the selected Shifter image."""
import sys
import socket
import subprocess

import basf2
import mdst
import reconstruction
import simulation
from generators import add_evtgen_generator
from ROOT import Belle2

if '--simulation-only' not in sys.argv:
    import fei
    from grafei_reference import write_hist
    from grafei_predict import PAYLOADS, payload
    for name in PAYLOADS:
        print(f'{name} {payload(name)}', flush=True)
print(f'{socket.gethostname()}: Belle II runtime imports passed', flush=True)
print(basf2.find_file('data/generators/evtgen/mixed.dec'))
subprocess.run(['basf2','--info'],check=True)
