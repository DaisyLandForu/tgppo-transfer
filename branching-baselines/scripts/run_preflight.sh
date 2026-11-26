#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROJECT="$ROOT/research/branching-baselines"
TBRANT="$ROOT/research/tgppo/setup/TBranT"
BINDING="$ROOT/research/tgppo/experiments/stage4/metrics_binding/src"
PYTHON="/home/duweiyue25/conda/envs/tgppo/bin/python"

if [[ ! -d "$PROJECT/.deps/python38/torch_geometric" || ! -d "$PROJECT/.deps/python38/torch_scatter" ]]; then
  bash "$PROJECT/scripts/install_tbrant_smoke_deps.sh"
fi

export PYTHONPATH="$PROJECT/src:$PROJECT/.deps/python38:$BINDING:$TBRANT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$ROOT/research/tgppo/solver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

set +e
"$PYTHON" "$PROJECT/scripts/asset_audit.py"
audit_rc=$?
"$PYTHON" "$PROJECT/scripts/scip_smoke.py" "$@"
scip_rc=$?
"$PYTHON" "$PROJECT/scripts/tbrant_scip6_smoke.py"
tbrant_rc=$?
env -u PYTHONPATH -u LD_LIBRARY_PATH \
  /home/duweiyue25/conda/envs/mamba-branching/bin/python \
  "$PROJECT/scripts/mamba_checkpoint_smoke.py"
mamba_rc=$?
PYSCIP310="$PROJECT/.deps/pyscipopt310-build-preflight/lib.linux-x86_64-cpython-310"
if [[ ! -f "$PYSCIP310/pyscipopt/scip.cpython-310-x86_64-linux-gnu.so" ]]; then
  bash "$PROJECT/scripts/build_scip6_py310_binding.sh"
fi
env -u PYTHONPATH PYTHONPATH="$PYSCIP310:$PROJECT/src:$ROOT/research/mamba-branching/code" \
  LD_LIBRARY_PATH="$ROOT/research/tgppo/solver/lib" \
  /home/duweiyue25/conda/envs/mamba-branching/bin/python \
  "$PROJECT/scripts/mamba_scip6_smoke.py"
mamba_scip_rc=$?
set -e

if (( audit_rc != 0 || scip_rc != 0 || tbrant_rc != 0 || mamba_rc != 0 || mamba_scip_rc != 0 )); then
  exit 1
fi
