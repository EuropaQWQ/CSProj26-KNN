# CSProj26-KNN

For this school project, I made a K-nearest neighbors (KNN) classifier in Python. It uses [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) for training and [CIFAR-10.1 v6](https://github.com/modestyachts/CIFAR-10.1) for testing. I tried eight values of `k` in both CIFAR-10(a holdout part that is not used in training) and CIFAR-10.1 to see how they change the results.

## How to run it

1. Install Miniconda or Anaconda if you do not already have Conda.
2. Clone this repository and double-click `run.bat` on Windows.
3. Open `results/k_metrics.png` to see how the scores change with `k`. The same folder has a confusion matrix, sample predictions, and a CSV with all the scores.

The first run sets up a separate Conda environment and may need internet access to install packages. The images are already in `data/`.

You can also run it from a terminal in the project folder. Skip the first command if the environment already exists.

```sh
conda env create --prefix ./.conda-env --file environment.yml
conda run --prefix ./.conda-env --no-capture-output python evaluate.py
```

## Example results

In this run, the validation set picked **k = 5**. The table shows the validation and test scores for all eight values of k. [Raw CSV](results/metrics.csv)

| k | Validation accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 | Picked on validation |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 36.80% | 25.40% | 28.31% | 25.40% | 24.22% | No |
| 3 | 37.04% | 27.45% | 31.03% | 27.45% | 26.32% | No |
| 5 | 37.14% | 27.70% | 32.02% | 27.70% | 26.10% | Yes |
| 7 | 37.08% | 28.55% | 34.24% | 28.55% | 27.07% | No |
| 9 | 36.78% | 28.70% | 34.88% | 28.70% | 26.91% | No |
| 15 | 35.92% | 28.25% | 34.49% | 28.25% | 26.20% | No |
| 25 | 35.12% | 28.50% | 35.75% | 28.50% | 26.44% | No |
| 35 | 34.16% | 27.40% | 36.34% | 27.40% | 25.35% | No |

![Scores for each k value](results/k_metrics.png)

![Confusion matrix for k = 5](results/confusion_matrix.png)

![Example test images and predictions for k = 5](results/test_examples.png)

Codex wrote most of the code because it was beyond what I could write on my own.
