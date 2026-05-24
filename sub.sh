#!/bin/bash

#SBATCH --job-name=BestDz
#SBATCH --output=BestDzOutput-%j.out
#SBATCH --error=BestDzError-%j.err
#SBATCH --time=8:00:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

echo "Container is being loaded..."

cd /mnt/lab/People/Ning/ZeroCNN
python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image


# Use container Python directly (no venv).
# Avoid pulling in incompatible ~/.local packages (pyarrow/pandas mismatches).
#export PYTHONNOUSERSITE=1
export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

echo "MPL is ", $MPLCONFIGDIR
echo "IPY is ", $IPYTHONDIR

# Optional tiny patch: sanitize old absolute notebook data paths -> local relative paths.
python3 - <<'PY'
import json, re
nb_path = "Zero CNN.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)
patterns = [
    r"/mnt/lab/People/Ning/ZeroCNN/",
    r"/mnt/lab/People/Ning/ZeroCNN/",
    r"/mnt/lab/People/Ning/ZeroCNN/",
    r"/mnt/lab/People/Ning/ZeroCNN/",
]
changed = False
for cell in nb.get("cells", []):
    if cell.get("cell_type") != "code":
        continue
    src = "".join(cell.get("source", []))
    new_src = src
    for p in patterns:
        new_src = re.sub(p, "./", new_src)
    if new_src != src:
        cell["source"] = [new_src]
        changed = True
if changed:
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f)
    print("Notebook path sanitized.")
else:
    print("Notebook path already clean.")
PY

# sanity check
python3 - <<'PY'
import tensorflow as tf
print("TF:", tf.__version__)
print("GPU:", tf.config.list_physical_devices('GPU'))
PY

USE_VENV=0 bash ./runall.sh
