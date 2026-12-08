"""
Run a notebook's code cells in order, like "Run All", with chosen settings.

Used by slurm/run_notebook.sbatch on the cluster. The notebook file itself is not changed;
its results are saved by the notebook's own code under results/.

Usage (from the repository folder):
    python scripts/run_notebook.py 02_cnn_offset.ipynb --condition B --desync skew
    python scripts/run_notebook.py 01_physics_vor_fit.ipynb --condition A --desync offset --quick
"""

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no screen on the cluster: save figures only

parser = argparse.ArgumentParser()
parser.add_argument("notebook")
parser.add_argument("--condition", choices=["A", "B"])
parser.add_argument("--desync", choices=["offset", "skew", "jitter"])
parser.add_argument("--quick", action="store_true", help="four participants only")
parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="change a setting line in the notebook, e.g. --set LEARNING_RATE=0.003")
arguments = parser.parse_args()

notebook_path = Path(arguments.notebook)
sys.path.insert(0, str(notebook_path.resolve().parent))
cells = ["".join(cell["source"]) for cell in json.loads(notebook_path.read_text(encoding="utf-8"))["cells"]
         if cell["cell_type"] == "code"]

# Change only the settings lines in the setup cell, and stop if one is not found.
replacements = [(r"^QUICK_RUN = (True|False)", f"QUICK_RUN = {arguments.quick}")]
if arguments.condition:
    replacements.append((r'^data_prep\.CONDITION = "[AB]"', f'data_prep.CONDITION = "{arguments.condition}"'))
if arguments.desync:
    replacements.append((r'^data_prep\.DESYNC_TYPE = "\w+"', f'data_prep.DESYNC_TYPE = "{arguments.desync}"'))
for setting in arguments.set:
    name, value = setting.split("=", 1)
    replacements.append((rf"^{re.escape(name)} = [^#\n]*", f"{name} = {value} "))
for pattern, replacement in replacements:
    hits = [i for i, cell in enumerate(cells) if re.search(pattern, cell, flags=re.MULTILINE)]
    if not hits:
        if notebook_path.name.startswith(("00", "04")) and "QUICK_RUN" in pattern:
            continue                         # notebooks 00 and 04 have no QUICK_RUN setting
        sys.exit(f"setting not found in {notebook_path.name}: {pattern}")
    cells[hits[0]] = re.sub(pattern, replacement, cells[hits[0]], count=1, flags=re.MULTILINE)

print(f"Running {notebook_path.name}: condition {arguments.condition}, timing error {arguments.desync}, "
      f"quick run {arguments.quick}, settings {arguments.set or 'as in the notebook'}", flush=True)
namespace = {"__name__": "__main__"}
for number, source in enumerate(cells, 1):
    started = time.time()
    try:
        exec(compile(source, f"<{notebook_path.name} cell {number}>", "exec"), namespace)
    except Exception:
        print(f"cell {number}/{len(cells)} FAILED", flush=True)
        traceback.print_exc()
        sys.exit(1)
    print(f"cell {number}/{len(cells)} done ({time.time() - started:.1f} s)", flush=True)
    if namespace.get("STOP_AFTER_THIS_CELL"):          # e.g. a tuning run stops after training
        print("stopping here, as the notebook asked", flush=True)
        break
else:
    print("all cells done", flush=True)
