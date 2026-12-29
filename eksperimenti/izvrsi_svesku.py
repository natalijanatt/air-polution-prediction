"""Izvršava svesku od prve ćelije u novom kernelu i posle svake ćelije čuva dotadašnji rezultat.

python -m eksperimenti.izvrsi_svesku projekat.ipynb modeli/istorija/2026-12-29/projekat.ipynb
"""
import argparse
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

from .istorija import ROOT


def execute(source, target):
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    code_cells = [index for index, cell in enumerate(notebook.cells) if cell.cell_type == "code"]
    started = {}

    def on_start(cell, cell_index):
        started[cell_index] = time.time()

    def on_done(cell, cell_index, execute_reply):
        nbformat.write(notebook, target)
        seconds = time.time() - started[cell_index]
        print(f"ćelija {cell_index}, {code_cells.index(cell_index) + 1} od {len(code_cells)}: {execute_reply['content']['status']}, {seconds:.1f} s", flush=True)

    client = NotebookClient(notebook, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}},
                            on_cell_start=on_start, on_cell_executed=on_done)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sveska", type=Path)
    parser.add_argument("rezultat", type=Path)
    arguments = parser.parse_args()
    try:
        execute(arguments.sveska, arguments.rezultat)
    except CellExecutionError as error:
        raise SystemExit(f"Izvršavanje je stalo na grešci. Delimična sveska je u {arguments.rezultat}.\n{error}")
    print("Sve ćelije su izvršene bez greške")
