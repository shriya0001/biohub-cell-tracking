"""Build the uploadable Kaggle notebook from the tested baseline module."""

import json
from pathlib import Path


root = Path(__file__).resolve().parents[1]
source = (root / "kaggle_baseline.py").read_text()

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# BioHub 3D Cell Tracking — fast baseline\n",
                "This notebook detects fluorescent nuclei as adaptive 3D local maxima, "
                "links them between consecutive frames in physical coordinates, validates "
                "the resulting graphs, and writes `submission.csv`.\n",
                "\n",
                "Run the smoke-test cell first in an interactive session. For the committed "
                "submission version, enable the full-run cell and use **Save & Run All**."
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.splitlines()],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Smoke test\n",
                "Processes two frames from one visible test video and checks the output schema. "
                "Delete or comment out this cell before committing the full run if desired."
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "smoke = build_submission(\n",
                "    output_path='/kaggle/working/submission_smoke.csv',\n",
                "    max_datasets=1,\n",
                "    max_frames=2,\n",
                ")\n",
                "display(smoke.head())\n",
                "print(smoke.row_type.value_counts())\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Full submission\n",
                "This is the cell that creates the competition output. It must finish during "
                "the committed notebook run."
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "submission = build_submission(\n",
                "    output_path='/kaggle/working/submission.csv',\n",
                ")\n",
                "display(submission.head())\n",
                "print(submission.groupby(['dataset', 'row_type']).size())\n",
            ],
        },
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
        "kaggle": {"accelerator": "none", "dataSources": [], "isInternetEnabled": False},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

(root / "biocell_kaggle_submission.ipynb").write_text(json.dumps(notebook, indent=1))
print(root / "biocell_kaggle_submission.ipynb")
