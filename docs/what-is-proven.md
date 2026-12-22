# What is proven

Each claim this project makes, with its proof. The tests are in [`tests/test_metrics.py`](https://github.com/ataturhan21/MNIST-Digit-Classification-PyTorch/blob/main/tests/test_metrics.py), and [GitHub Actions](https://github.com/ataturhan21/MNIST-Digit-Classification-PyTorch/actions/workflows/checks.yml) runs them. "Start check" is `./start.sh`, whose output is on the [demo page](index.md).

| Claim | Proof | State |
| --- | --- | --- |
| The notebook's cells run in order from the 2 data files to `submission.csv` | Start check: 14 cells, 297 rows written | proven |
| `submission.csv` has the columns `ImageId` and `Label`, numbered from 1 | Start check: compared by `demo.py` | proven |
| The model learns to read digits | Start check: 286 of 297 new digits right (96.3%) on the small scikit-learn images; guessing gives about 10%. `demo.py` fails at 90% or less | proven |
| It runs on a normal processor, without a graphics card | Start check; the `start` job in GitHub Actions repeats it | proven |
| Losses count each digit once, also in a partial batch | `tests/test_metrics.py` | proven |

## Not proven yet

| Claim | What is missing | State |
| --- | --- | --- |
| Accuracy on the Kaggle Digit Recognizer data | A recorded run with the Kaggle files, which need an account | not proven |
| A place or score on the Kaggle leaderboard | A submission with its score | not proven |
| The same result on every computer | Seeds are fixed, but library versions and processors can change the numbers | not proven |
