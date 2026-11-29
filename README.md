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

## How the classifier works

### Turning a picture into a vector

Each picture starts as a 32 × 32 grid of RGB pixels. I divide the grid into 2 × 2 blocks and average the four red values, four green values, and four blue values in each block. This makes a 16 × 16 RGB image. For example, if the four red values in a block are 100, 120, 140, and 160, the new red value is 130.

I read the smaller image row by row, from left to right, and put each pixel's red, green, and blue values next to each other. This gives one vector of **16 × 16 × 3 = 768 numbers** per image. The program does this for training, validation, and test pictures.

### Predicting a class

KNN stores the training vectors and their class labels. For a new picture, it compares the picture's vector with each training vector using Euclidean distance. The distance is the square root of the sum of the squared differences between matching values. The program ranks the neighbors by squared distance, which gives the same order.

The closest `k` training pictures each get one vote. The class with the most votes wins. If two or more classes tie, the closest neighbor from any of those classes decides the prediction.

### Training, validation, and external testing

1. **Train and validate on CIFAR-10.** I start with the 50,000 images in the official training split. With random seed 42, I set aside 500 images from each of the 10 classes. That leaves **45,000 images (90%)** for training and **5,000 images (10%)** for validation.
2. **Choose k on the holdout.** I use the same 5,000 validation images to compare `k = 1, 3, 5, 7, 9, 15, 25, 35`. The highest validation accuracy wins. If two values score the same, I pick the smaller one.
3. **Test on CIFAR-10.1 v6.** After choosing k, I put the validation images back in the training pool and fit KNN on **all 50,000 CIFAR-10 training images**. I compare the eight k values on **2,000 external test images**, with **200 per class**. The program uses those images only for testing and skips the original 10,000-image CIFAR-10 test split.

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

### Scores by k

The **left panel** plots accuracy on the 5,000 CIFAR-10 validation images. The **right panel** plots accuracy, macro precision, macro recall, and macro F1 on the 2,000 CIFAR-10.1 test images. In both panels, the horizontal axis is k, the vertical axis is the score in percent, and the dotted line marks k = 5.

Accuracy is the fraction of images classified correctly. Precision measures how often a predicted class is correct, recall measures how many images of a class are found, and F1 combines precision and recall. I calculate the macro scores by finding each class's score first and then averaging across classes. Since every test class has 200 images, macro recall and accuracy share one line.

![Scores for each k value](results/k_metrics.png)

### Confusion matrix

This matrix counts predictions for all 2,000 CIFAR-10.1 test images at k = 5. The rows show the true class and the columns show the predicted class. The diagonal cells count correct predictions. The other cells show which classes got mixed up.

![Confusion matrix for k = 5](results/confusion_matrix.png)

### Prediction examples

These are the first CIFAR-10.1 test images from each of the 10 classes. The figure uses the original 32 × 32 pixels of each image and shows its true label and the program's prediction at k = 5. Green labels mark correct predictions and red labels mark mistakes.

![Example test images and predictions for k = 5](results/test_examples.png)

Codex wrote most of the code because it was beyond what I could write on my own.
