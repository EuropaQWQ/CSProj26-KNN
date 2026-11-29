"""Load the bundled datasets from local files."""

import gzip
import hashlib

import numpy as np


CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

TRAIN_BATCH_CHECKSUMS = (
    "015f166ddbcc24fa67fb797751e39800bb5f3df239f6d1c54e4e3aa1c9998fa7",
    "14547281f0eb88c99caa82ce17bf0c1a92d69a51c65da89c83c8e81122f6c5c3",
    "535e4fce90eb37c7b263d23786874ba394bf24ed8054500be3cbe5681a3297c3",
    "b2f53d0bab80874688252f4952ca110fbba4c2389244ce589f15722e4a813e8c",
    "51a56b0434f985eaf3c1d6b14f3da64ce592353ab6e1a21f9e001856a8caabb7",
)


def verified_file(directory, filename, checksum):
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Dataset checksum mismatch: {path}")
    return path


def load_cifar10(directory):
    records = np.empty((50_000, 3073), dtype=np.uint8)
    for index, checksum in enumerate(TRAIN_BATCH_CHECKSUMS):
        path = verified_file(directory, f"data_batch_{index + 1}.bin.gz", checksum)
        with gzip.open(path, "rb") as stream:
            batch = np.frombuffer(stream.read(), dtype=np.uint8).reshape(10_000, 3073)
        start = index * 10_000
        records[start:start + 10_000] = batch
    images = records[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, records[:, 0].astype(np.intp)


def load_external(directory):
    images_file = verified_file(
        directory, "cifar10.1_v6_data.npy",
        "2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6",
    )
    labels_file = verified_file(
        directory, "cifar10.1_v6_labels.npy",
        "ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448",
    )
    return np.load(images_file, allow_pickle=False), np.load(
        labels_file, allow_pickle=False
    ).astype(np.intp)
