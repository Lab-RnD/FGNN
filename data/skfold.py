import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import config

train_x_name = "train_x.npy"
train_y_name = "train_y.npy"


def load_data(nrows=None):
    print("Loading Data...")

    train_x = pd.read_csv(
        config.TRAIN_X,
        header=None,
        sep=' ',
        nrows=nrows,
        dtype=np.float64   # np.float is deprecated
    ).values

    train_y = pd.read_csv(
        config.TRAIN_Y,
        header=None,
        sep=' ',
        nrows=nrows,
        dtype=np.int32
    ).values.ravel()

    assert train_x.shape[0] == train_y.shape[0]

    print(f"Loading Data: [{train_y.shape[0]}] samples")
    return train_x, train_y


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_x_y(fold_index, train_x, train_y):
    print("Save_x_y Start...")
    for i, part_index in enumerate(fold_index):
        print(f" > part {i + 1}")

        part_dir = os.path.join(config.DATA_PATH, f"part{i + 1}")
        ensure_dir(part_dir)

        # Fast NumPy indexing instead of Python list comprehension
        X_part = train_x[part_index]
        y_part = train_y[part_index]

        np.save(os.path.join(part_dir, train_x_name), X_part)
        np.save(os.path.join(part_dir, train_y_name), y_part)
    print("Save_x_y Done")

def save_i(fold_index):
    print("Save_I Loading csv")

    train_i = pd.read_csv(
        config.TRAIN_I,
        header=None,
        sep=' ',
        dtype=np.int32
    ).values

    feature_size = np.array([train_i.max() + 1])
    np.save(os.path.join(config.DATA_PATH, "feature_size.npy"), feature_size)

    print(f"Save_I Tran_I [{len(train_i)}], Feature [{feature_size}]")

    print("Save_I Saving")
    for i, part_index in enumerate(fold_index):
        print(f" > part {i + 1}")

        part_dir = os.path.join(config.DATA_PATH, f"part{i + 1}")
        ensure_dir(part_dir)

        Xi_part = train_i[part_index]
        np.save(os.path.join(part_dir, "train_i.npy"), Xi_part)
    print("Save_I Saving Done")

def main():
    print("SKFold Start...")
    train_x, train_y = load_data()

    print("SKFold Creating Stratified KFold...")
    skf = StratifiedKFold(
        n_splits=config.SPLIT,
        shuffle=True,
        random_state=config.SEED
    )

    fold_index = [valid_idx for _, valid_idx in skf.split(train_x, train_y)]

    print(f"SKFold Folds: [{len(fold_index)}]")

    # Save fold indices (object dtype to support different fold sizes safely)
    np.save(
        os.path.join(config.DATA_PATH, "fold_index.npy"),
        np.array(fold_index, dtype=object)
    )
    print("SKFold Folds Saved: fold_index.npy")

    print("SKFold save_x_y")
    save_x_y(fold_index, train_x, train_y)
    print("SKFold save_x_y Done")

    print("SKFold save_i")
    save_i(fold_index)
    print("SKFold save_i Done")

    print("SKFold Complete")


if __name__ == "__main__":
    main()
