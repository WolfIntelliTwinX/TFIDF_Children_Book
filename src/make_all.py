"""Run the notebook top to bottom and save it with its outputs.

All figures in assets/ and assets/results.json are created by the notebook cells.
Usage:  python -m src.make_all
"""
import os

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks", "tfidf-story-search.ipynb")


def main():
    nb = nbformat.read(NB, as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": os.path.join(ROOT, "notebooks")}})
    client.env = {**os.environ, "PYTHONPATH": ROOT}
    client.execute()
    nbformat.write(nb, NB)
    print("notebook executed and saved:", NB)


if __name__ == "__main__":
    main()
