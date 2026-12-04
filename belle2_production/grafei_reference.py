"""Use the release's label writer without importing the graFEI neural network."""
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path

package = find_spec('grafei')
if package is None or not package.submodule_search_locations:
    raise ImportError('The loaded Belle II release does not provide grafei')
source = Path(next(iter(package.submodule_search_locations))) / 'modules' / 'LCASaverModule.py'
spec = spec_from_file_location('belle2_release_lca_saver', source)
module = module_from_spec(spec)
spec.loader.exec_module(module)
LCASaverModule = module.LCASaverModule
write_hist = module.write_hist
