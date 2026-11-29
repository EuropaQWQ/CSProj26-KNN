"""Train on CIFAR-10 and compare k values on the CIFAR-10.1 v6 test set."""

import argparse
import csv
import os
from pathlib import Path

# Keep the plot cache in the project as well as the Conda environment.
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from datasets import CLASSES, load_cifar10, load_external
from knn import KNNClassifier, pixel_features


DEFAULT_K = (1, 3, 5, 7, 9, 15, 25, 35)


def stratified_split(labels, seed):
    rng = np.random.default_rng(seed)
    validation = np.concatenate([
        rng.choice(np.flatnonzero(labels == label), 500, replace=False)
        for label in range(len(CLASSES))
    ])
    train_mask = np.ones(len(labels), dtype=bool)
    train_mask[validation] = False
    return train_mask, validation


def confusion_matrix(truth, prediction):
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int32)
    np.add.at(matrix, (truth, prediction), 1)
    return matrix


def metrics(matrix):
    correct = np.diag(matrix)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)

    def ratio(numerator, denominator):
        return np.divide(
            numerator, denominator, out=np.zeros(len(CLASSES)), where=denominator != 0
        )

    return {
        "test_accuracy": correct.sum() / matrix.sum(),
        "test_macro_precision": ratio(correct, predicted).mean(),
        "test_macro_recall": ratio(correct, actual).mean(),
        "test_macro_f1": ratio(2 * correct, predicted + actual).mean(),
    }


def plot_metrics(results, selected_k, destination):
    fig, (validation, external) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    k_values = [row["k"] for row in results]
    validation.plot(
        k_values, [100 * row["validation_accuracy"] for row in results],
        "o-", color="#315bae", label="Accuracy",
    )
    validation.set_title("CIFAR-10 holdout · 5,000 images")
    # On this balanced test set, accuracy and macro recall coincide.
    for key, label, color, style in (
        ("test_accuracy", "Accuracy / macro recall", "#315bae", "o-"),
        ("test_macro_precision", "Macro precision", "#087f70", "s--"),
        ("test_macro_f1", "Macro F1", "#b44c32", "^-."),
    ):
        external.plot(k_values, [100 * row[key] for row in results], style,
                      color=color, label=label)
    external.set_title("CIFAR-10.1 v6 · 2,000 external images")
    for ax in (validation, external):
        ax.axvline(selected_k, color="#64748b", linestyle=":", label=f"Validated k = {selected_k}")
        ax.set(xlabel="Number of neighbors (k)", ylabel="Score (%)", xticks=k_values)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_confusion(matrix, selected_k, destination):
    fig, ax = plt.subplots(figsize=(8, 6.5), layout="constrained")
    plot = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(plot, ax=ax, label="Images")
    ax.set(
        title=f"External test confusion matrix · k = {selected_k}",
        xlabel="Predicted class", ylabel="True class",
        xticks=range(len(CLASSES)), yticks=range(len(CLASSES)), yticklabels=CLASSES,
    )
    ax.set_xticklabels(CLASSES, rotation=35, ha="right")
    for (row, column), count in np.ndenumerate(matrix):
        ax.text(column, row, str(count), ha="center", va="center",
                color="white" if count > matrix.max() / 2 else "#18283d")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_examples(images, truth, predictions, selected_k, destination):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5), layout="constrained")
    fig.suptitle(f"CIFAR-10.1 v6 predictions · k = {selected_k}")
    for label, ax in enumerate(axes.flat):
        index = np.flatnonzero(truth == label)[0]
        prediction = predictions[index]
        ax.imshow(images[index], interpolation="nearest")
        ax.set_title(f"True: {CLASSES[label]}\nPred: {CLASSES[prediction]}",
                     fontsize=9, color="#087f70" if prediction == label else "#b44c32")
        ax.set_axis_off()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", nargs="+", type=int, default=DEFAULT_K)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="directory containing the local dataset files")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    k_values = sorted(set(args.k))
    if not 1 <= k_values[0] <= k_values[-1] <= 45_000:
        parser.error("Each k must be between 1 and 45000")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        train_images, train_labels = load_cifar10(args.data_dir)
        test_images, test_labels = load_external(args.data_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Dataset error: {error}\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_features = pixel_features(train_images)
    test_features = pixel_features(test_images)
    train_mask, validation = stratified_split(train_labels, args.seed)

    model = KNNClassifier(len(CLASSES))
    print("Validating k on 5,000 CIFAR-10 images ...", flush=True)
    model.fit(train_features[train_mask], train_labels[train_mask])
    validation_predictions = model.predict_many(train_features[validation], k_values)
    validation_accuracy = {
        k: np.mean(labels == train_labels[validation])
        for k, labels in validation_predictions.items()
    }
    selected_k = max(k_values, key=lambda k: (validation_accuracy[k], -k))

    print(f"Selected k = {selected_k}. Testing on 2,000 CIFAR-10.1 images ...", flush=True)
    model.fit(train_features, train_labels)
    predictions = model.predict_many(test_features, k_values)
    matrices = {k: confusion_matrix(test_labels, labels) for k, labels in predictions.items()}
    results = [
        {"k": k, "validation_accuracy": validation_accuracy[k], **metrics(matrices[k]),
         "selected_on_validation": k == selected_k}
        for k in k_values
    ]

    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    plot_metrics(results, selected_k, args.output_dir / "k_metrics.png")
    plot_confusion(matrices[selected_k], selected_k, args.output_dir / "confusion_matrix.png")
    plot_examples(test_images, test_labels, predictions[selected_k], selected_k,
                  args.output_dir / "test_examples.png")
    for row in results:
        print(f"k={row['k']:>2}  validation={row['validation_accuracy']:.2%}  "
              f"external test={row['test_accuracy']:.2%}")
    print(f"Saved charts and metrics to {args.output_dir}")


if __name__ == "__main__":
    main()
