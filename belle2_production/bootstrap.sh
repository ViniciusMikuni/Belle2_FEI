#!/usr/bin/env bash
set -eo pipefail
release=$1
shift
setup=/cvmfs/belle.cern.ch/tools/b2setup
if [[ ! -r "$setup" ]]; then
  echo "Belle II setup unavailable at $setup inside Shifter; check the belle.cern.ch mount on this node." >&2
  exit 2
fi
source "$setup" "$release"
command -v basf2 >/dev/null || { echo "basf2 missing after loading $release" >&2; exit 2; }
[[ "${BELLE2_RELEASE:-}" == "$release" ]] || { echo "Loaded release ${BELLE2_RELEASE:-unset}, expected $release" >&2; exit 2; }
exec "$@"
