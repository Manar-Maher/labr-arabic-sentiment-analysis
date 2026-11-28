"""Execute only the saved-prediction notebook in this Python environment."""

from pathlib import Path
import os
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "team_model_evaluation.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    # Override the launch command in memory: never depend on a global python3
    # kernelspec, and never register or modify a user's installed kernel.
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-B", "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    manager.kernel_spec.env = {**manager.kernel_spec.env, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "module://matplotlib_inline.backend_inline"}
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    client = NotebookClient(notebook, km=manager, timeout=600,
                            resources={"metadata": {"path": str(root)}})
    client.execute(cleanup_kc=True)
    notebook.metadata["language_info"]["version"] = sys.version.split()[0]
    nbformat.write(notebook, path)
    print("Prediction-only team notebook executed: eight configurations, three splits.")


if __name__ == "__main__":
    main()
