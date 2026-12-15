"""
Run a notebook from top to bottom, like "Run All", with chosen settings, and save a filled-in copy.

Used by slurm/run_notebook.sbatch on the cluster. The notebook file itself is not changed. The copy,
with every output and figure inside it, is saved next to that run's other results:
    results/<notebook>/<settings>/<notebook>_executed.ipynb
Printed output (such as training progress) also appears here as it happens, for the Slurm log.

Usage (from the repository folder):
    python scripts/run_notebook.py 02_cnn_offset.ipynb --condition B --desync skew
    python scripts/run_notebook.py 01_physics_vor_fit.ipynb --condition A --desync offset --quick
"""

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_client.manager import KernelManager
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

parser = argparse.ArgumentParser()
parser.add_argument("notebook")
parser.add_argument("--condition", choices=["A", "B"])
parser.add_argument("--desync", choices=["offset", "skew", "jitter"])
parser.add_argument("--quick", action="store_true", help="four participants only")
parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="change a setting line in the notebook, e.g. --set LEARNING_RATE=0.003")
arguments = parser.parse_args()

notebook_path = Path(arguments.notebook).resolve()
notebook = nbformat.read(notebook_path, as_version=4)
code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]

# Change only the settings lines, and stop if one is not found.
replacements = [(r"^QUICK_RUN = (True|False)", f"QUICK_RUN = {arguments.quick}")]
if arguments.condition:
    replacements.append((r'^data_prep\.CONDITION = "[AB]"', f'data_prep.CONDITION = "{arguments.condition}"'))
if arguments.desync:
    replacements.append((r'^data_prep\.DESYNC_TYPE = "\w+"', f'data_prep.DESYNC_TYPE = "{arguments.desync}"'))
for setting in arguments.set:
    name, value = setting.split("=", 1)
    replacements.append((rf"^{re.escape(name)} = [^#\n]*", f"{name} = {value} "))
for pattern, replacement in replacements:
    matching_cells = [cell for cell in code_cells if re.search(pattern, cell.source, flags=re.MULTILINE)]
    if not matching_cells:
        if notebook_path.name.startswith(("00", "04")) and "QUICK_RUN" in pattern:
            continue                         # notebooks 00 and 04 have no QUICK_RUN setting
        sys.exit(f"setting not found in {notebook_path.name}: {pattern}")
    matching_cells[0].source = re.sub(pattern, replacement, matching_cells[0].source, count=1, flags=re.MULTILINE)


class PrintingClient(NotebookClient):
    """Also prints each cell's printed text, so progress shows up in the Slurm log."""
    def output(self, outs, msg, display_id, cell_index):
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        return super().output(outs, msg, display_id, cell_index)


def ask_kernel(client, expression):
    """Run one line in the notebook's kernel and return what it prints (not saved in the notebook)."""
    question = nbformat.v4.new_code_cell(f"print({expression})")
    notebook.cells.append(question)
    try:
        client.execute_cell(question, len(notebook.cells) - 1)
    finally:
        notebook.cells.pop()
    return "".join(output.get("text", "") for output in question.outputs).strip()


# Run the kernel with this same Python, whatever kernels are installed elsewhere.
kernel_folder = Path(tempfile.mkdtemp()) / "this_python"
kernel_folder.mkdir()
(kernel_folder / "kernel.json").write_text(json.dumps({
    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "this python", "language": "python"}))
kernel_manager = KernelManager(kernel_name="this_python",
                               kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_folder.parent)]))
client = PrintingClient(notebook, km=kernel_manager, timeout=None, allow_errors=False,
                        resources={"metadata": {"path": str(notebook_path.parent)}})

print(f"Running {notebook_path.name}: condition {arguments.condition}, timing error {arguments.desync}, "
      f"quick run {arguments.quick}, settings {arguments.set or 'as in the notebook'}", flush=True)
failed = False
with client.setup_kernel():
    for number, cell in enumerate(code_cells, 1):
        started = time.time()
        try:
            client.execute_cell(cell, notebook.cells.index(cell))
        except CellExecutionError as error:
            print(f"cell {number}/{len(code_cells)} FAILED\n{error}", flush=True)
            failed = True
            break
        print(f"cell {number}/{len(code_cells)} done ({time.time() - started:.1f} s)", flush=True)
        if "STOP_AFTER_THIS_CELL" in cell.source and ask_kernel(client, "bool(STOP_AFTER_THIS_CELL)") == "True":
            print("stopping here, as the notebook asked", flush=True)
            break
    else:
        print("all cells done", flush=True)

    # Save the filled-in copy with this run's results. 00 and 04 have no settings folder; 05 onwards
    # (impact and mitigation) cover every condition themselves, and keep quick runs in a separate folder.
    results_folder = notebook_path.parent / "results" / notebook_path.stem
    if notebook_path.name[:2] >= "05":
        if arguments.quick:
            results_folder = results_folder / "quick_run"
    elif not notebook_path.name.startswith(("00", "04")):
        try:
            results_folder = results_folder / ask_kernel(client, "data_prep.settings_label()")
        except CellExecutionError:                       # failed before the settings were read
            results_folder = results_folder / "failed_before_settings"
    tuning_label = "".join(f"__{setting.replace('=', '-')}" for setting in arguments.set)

results_folder.mkdir(parents=True, exist_ok=True)
executed_path = results_folder / f"{notebook_path.stem}_executed{tuning_label}.ipynb"
nbformat.write(notebook, executed_path)
print(f"saved the filled-in notebook to {executed_path.relative_to(notebook_path.parent)}", flush=True)
sys.exit(1 if failed else 0)
