# MNIST Digit Classification with PyTorch

**Live demo:** https://ataturhan21.github.io/MNIST-Digit-Classification-PyTorch/ (a recorded run)

Each claim and its proof: [What is proven](docs/what-is-proven.md).

A notebook for Kaggle's Digit Recognizer competition. It reads labeled and unlabeled pixel CSV files, trains a fully connected PyTorch classifier, and exports submission predictions.

**[Open the notebook](mnist_digit_classification.ipynb)** · **[Dependencies](requirements.txt)**

## Start with 1 command

```bash
git clone https://github.com/ataturhan21/MNIST-Digit-Classification-PyTorch.git
cd MNIST-Digit-Classification-PyTorch
./start.sh
```

It needs only [uv](https://docs.astral.sh/uv/getting-started/installation/). It runs the notebook's own cells on 1,797 small digit images from scikit-learn, so no Kaggle account is needed.

## Model and workflow

- Normalize 784 pixel values to the range 0–1.
- Split the labeled CSV into 80% training and 20% validation data with `random_state=42`.
- Train a 784 → 128 → 64 → 10 network with ReLU activations, cross-entropy loss, and Adam at a learning rate of 0.001.
- Use batches of 64 and 10 epochs in the default training call.
- Generate `submission.csv` with `ImageId` and `Label` columns.

The implementation uses the Kaggle competition CSVs rather than downloading MNIST through `torchvision.datasets`.

## Run on Kaggle

1. Create a notebook and attach the [Digit Recognizer competition data](https://www.kaggle.com/competitions/digit-recognizer/data).
2. Import `mnist_digit_classification.ipynb`.
3. Confirm the competition files are at `/kaggle/input/digit-recognizer/train.csv` and `/kaggle/input/digit-recognizer/test.csv`. **Loading the Dataset** uses that folder whenever it exists.

4. Run the cells in order, then download `submission.csv` from the working directory.

The current code runs on the CPU; it does not move the model or input tensors to a GPU.

## Run locally

```bash
git clone https://github.com/ataturhan21/MNIST-Digit-Classification-PyTorch.git
cd MNIST-Digit-Classification-PyTorch
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install -r requirements.txt notebook
jupyter notebook mnist_digit_classification.ipynb
```

Download `train.csv` and `test.csv` from the competition and put them in a `data/` folder next to the notebook; the notebook reads from `data/` when the Kaggle input folder does not exist. The dataset and trained weights are not included, and `data/` and `submission.csv` are ignored by Git.

## Reproducibility

The notebook seeds NumPy and PyTorch and uses a fixed validation split. Saved metadata records Python 3.10.14, but the dependency list is unpinned; record the package versions used for a new run. Seeds do not guarantee identical results across every platform or package version.

The notebook is committed without saved outputs, so no validation accuracy or leaderboard score on the Kaggle data is reported here. Run it to produce the per-epoch training loss, validation loss and validation accuracy.

## Reliability checks

Training and validation losses are weighted by the number of samples, including partial batches. Validation accuracy uses the supplied loader rather than a global dataset. Focused checks use small tensor/model doubles; they validate metric arithmetic without training PyTorch or reproducing model accuracy.

The checks need only NumPy:

```bash
python -m pip install numpy
python -m unittest discover -s tests -v
```

The GitHub Actions workflow runs them on Ubuntu and Windows, installs only NumPy, and performs no model downloads or training.

## Copyright

© Ata Turhan. All rights reserved. This repository has no open-source license: its code may not be copied, modified or redistributed.
