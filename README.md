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

Codex wrote most of the code because it was beyond what I could write on my own.
