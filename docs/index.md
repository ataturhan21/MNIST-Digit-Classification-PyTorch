# MNIST Digit Classification: recorded run

A small neural network learns to read handwritten digits. This is the real output of 1 command, `./start.sh`, on a normal processor. It runs the notebook's own cells: load, split, train 10 times through the data, predict, and write `submission.csv`.

The Kaggle files need an account, so this run uses 1,797 real digit images that come with [scikit-learn](https://scikit-learn.org/stable/datasets/toy_dataset.html#optical-recognition-of-handwritten-digits-dataset). They are smaller than the Kaggle images (8 x 8 pixels, enlarged to 28 x 28). The result says nothing about the Kaggle score.

```text
1,500 labeled digits to learn from, 297 digits to predict
Epoch 1/10
Train Loss: 1.9976
Validation Loss: 1.5326
Validation Accuracy: 75.67%
------------------------------
Epoch 2/10
Train Loss: 1.0353
Validation Loss: 0.6525
Validation Accuracy: 85.67%
------------------------------
Epoch 3/10
Train Loss: 0.4577
Validation Loss: 0.4284
Validation Accuracy: 87.33%
------------------------------
Epoch 4/10
Train Loss: 0.2858
Validation Loss: 0.2902
Validation Accuracy: 91.67%
------------------------------
Epoch 5/10
Train Loss: 0.2148
Validation Loss: 0.2480
Validation Accuracy: 91.67%
------------------------------
Epoch 6/10
Train Loss: 0.1731
Validation Loss: 0.2303
Validation Accuracy: 93.33%
------------------------------
Epoch 7/10
Train Loss: 0.1488
Validation Loss: 0.2021
Validation Accuracy: 93.33%
------------------------------
Epoch 8/10
Train Loss: 0.1278
Validation Loss: 0.1989
Validation Accuracy: 93.00%
------------------------------
Epoch 9/10
Train Loss: 0.1172
Validation Loss: 0.1838
Validation Accuracy: 94.00%
------------------------------
Epoch 10/10
Train Loss: 0.0990
Validation Loss: 0.1866
Validation Accuracy: 93.67%
------------------------------
Submission file created: submission.csv
submission.csv: 297 rows, 286 of 297 digits right (96.3%); guessing gives about 10%
OK: the notebook's model read more than 90% of the new digits
```

"Epoch" is 1 pass through the training digits. "Loss" is the size of the mistakes: lower is better. The last 297 digits were never shown to the model before.

## Run it yourself

```bash
git clone https://github.com/ataturhan21/MNIST-Digit-Classification-PyTorch.git
cd MNIST-Digit-Classification-PyTorch
./start.sh
```

It needs [uv](https://docs.astral.sh/uv/getting-started/installation/), which fetches Python and the libraries. The 1st start downloads PyTorch, so it takes longer. Your numbers can differ a little on another computer.

[What is proven, and what is not](what-is-proven.md) · [Source code](https://github.com/ataturhan21/MNIST-Digit-Classification-PyTorch)
