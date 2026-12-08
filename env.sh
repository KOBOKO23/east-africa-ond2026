# Source this at the start of every session:  source env.sh
# Sets the data paths and loads Python on Atos. On the Mac it only sets paths.

if [ -n "${HPCPERM:-}" ]; then
    # Atos
    export EA_DATA="$HPCPERM/ea_ond2026"
    export EA_WORK="$SCRATCH/ea_ond2026"
    module load python3 >/dev/null 2>&1 || echo "env.sh: could not load python3 module"
else
    # Mac or elsewhere: keep a small local copy beside the repo unless told otherwise
    export EA_DATA="${EA_DATA:-$HOME/ea_ond2026_data}"
    export EA_WORK="${EA_WORK:-$EA_DATA/work}"
fi

export EA_REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PYTHONPATH="$EA_REPO/src${PYTHONPATH:+:$PYTHONPATH}"

echo "EA_DATA=$EA_DATA"
echo "EA_WORK=$EA_WORK"
