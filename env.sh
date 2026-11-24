# source env.sh
#
# Every script imports SNAP's model and data code (src/, datasets/, utils/,
# conf_input/) and reads checkpoints/ and data_examples/ from SNAP_ROOT.
# Default: this repo, which carries that code.  Set SNAP_ROOT beforehand to
# use a different SNAP checkout instead.
export PDNORM_DIAG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SNAP_ROOT="${SNAP_ROOT:-$PDNORM_DIAG}"
export PYTHONPATH="$SNAP_ROOT:$PDNORM_DIAG/experiments/_lib${PYTHONPATH:+:$PYTHONPATH}"
