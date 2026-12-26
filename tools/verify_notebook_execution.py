"""Execute the output-free research notebook in its clean virtual-env kernel."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    source = Path("notebooks/qgraph_xai_reproducibility.ipynb")
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    if any(cell.get("outputs") for cell in notebook.cells if cell.cell_type == "code"):
        raise AssertionError("Source notebook contains transient outputs")
    client = NotebookClient(notebook, timeout=180, kernel_name="qgraph-xai", resources={"metadata": {"path": str(Path.cwd())}})
    executed = client.execute()
    code_cells = [cell for cell in executed.cells if cell.cell_type == "code"]
    if any(cell.execution_count is None for cell in code_cells):
        raise AssertionError("A code cell did not execute")
    out = Path("runs/notebook_execution_check.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(executed, out)
    result = {
        "status": "pass", "source": str(source), "kernel": "qgraph-xai",
        "code_cells_executed": len(code_cells),
        "source_outputs_cleared": True,
        "executed_copy": str(out),
        "scope": "Current development notebook; final result/explanation cells pending completed experiments",
    }
    Path("runs/notebook_execution_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


