# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "matplotlib==3.10.7", "scikit-learn==1.8.0", "torch==2.9.1"]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""Runs the notebook's own cells on the small public digit images inside scikit-learn.

The Kaggle files need an account, so this demo writes train.csv and test.csv in the same
format from 1,797 real handwritten digits (8 x 8 pixels, enlarged to 28 x 28).
"""
import json
import os
import pathlib
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

NOTEBOOK = pathlib.Path(__file__).resolve().parent / "mnist_digit_classification.ipynb"
# The first words of each cell to run, in notebook order. The 2 cells that only show the data are left out.
CELLS = [
    "# Importing Necessary Libraries", "# Load the MNIST Dataset", "# Data Preprocessing",
    "# Train-Validation Split", "# Create DataLoaders", "# Define the Neural Network Model",
    "# Metrics are averaged", "train_model(", "# Load the unlabeled test data", "# Prepare Test Dataset",
    "test_dataset =", "# Make Predictions", "test_predictions =", "# Save Results",
]


def write_kaggle_files(folder):
    digits = load_digits()
    images = np.kron(digits.images, np.ones((1, 3, 3)))
    images = np.pad(images, ((0, 0), (2, 2), (2, 2))) * 255 / 16
    pixels = pd.DataFrame(images.reshape(len(images), -1).round().astype(int),
                          columns=[f"pixel{i}" for i in range(784)])
    order = np.random.default_rng(0).permutation(len(pixels))
    train, test = order[:1500], order[1500:]
    folder.mkdir()
    pixels.iloc[train].assign(label=digits.target[train]).to_csv(folder / "train.csv", index=False)
    pixels.iloc[test].to_csv(folder / "test.csv", index=False)
    return digits.target[test]


def main():
    sources = ["".join(cell["source"]) for cell in json.loads(NOTEBOOK.read_text("utf-8"))["cells"]
               if cell["cell_type"] == "code"]
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        answers = write_kaggle_files(pathlib.Path("data"))
        print("1,500 labeled digits to learn from, 297 digits to predict", flush=True)
        scope = {"__name__": "__main__"}
        for start in CELLS:
            found = [source for source in sources if source.lstrip().startswith(start)]
            assert len(found) == 1, f"{len(found)} cells start with {start!r}"
            exec(compile(found[0], start, "exec"), scope)
        submission = pd.read_csv("submission.csv")
        os.chdir(NOTEBOOK.parent)
    assert list(submission.columns) == ["ImageId", "Label"]
    assert submission["ImageId"].tolist() == list(range(1, 298))
    right = int((submission["Label"].to_numpy() == answers).sum())
    print(f"submission.csv: 297 rows, {right} of 297 digits right ({100 * right / 297:.1f}%); guessing gives about 10%")
    assert right / 297 > 0.9, "the model must read more than 90% of the new digits"
    print("OK: the notebook's model read more than 90% of the new digits")


if __name__ == "__main__":
    main()
