#this is the file for the owl's neural network where data is split into training, testing, and validation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_COLS = ["itd_us", "ild_db"]
OUTPUT_COLS = ["az_deg", "el_deg"]
LABEL_SCALE = np.array([90, 60])

def load_dataset(file_path, shuffle, seed):
#loads dataset from csv file and optionally shuffles the data
    df = pd.read_csv(file_path)
    x = df[INPUT_COLS].to_numpy()
    y = df[OUTPUT_COLS].to_numpy()

    if shuffle:
        np.random.seed(seed)
        shuffled_indices = np.random.permutation(len(y))
        x = x[shuffled_indices]
        y = y[shuffled_indices]

    return x, y

def train_val_test_split(x, y, train_ratio = 0.8, val_ratio = 0.1, test_ratio = 0.1):
#splits the dataset into parts for training, validating, and testing
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1):
        raise ValueError("Ratios must sum to 1")
    n = len(x)

    n_train = int(n * train_ratio)
    val_end = n_train + int(n * val_ratio)

    x_train = x[:n_train]
    y_train = y[:n_train]
    x_val = x[n_train:val_end]
    y_val = y[n_train:val_end]
    x_test = x[val_end:]
    y_test = y[val_end:]

    return x_train, y_train, x_val, y_val, x_test, y_test

def fit_scaler(x_train):
#finds standard deviation and mean of each input col from just training data
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)

    return mean, std

def apply_scaler(x, mean, std):
#scales data using the mean and std found in get_scaler
    
    return (x - mean) / std

def scale_outputs(y):
#neural networks learn better with smaller values but right now the output for az and el are between -90,90 and -60,60
#so this function scales it by dividing the outputs by [90, 60] to make it smaller values
    scaled_y = y / LABEL_SCALE
    return scaled_y

def unscale_outputs(scaled_y):
#undoes the scaling did in scale_outputs to revert the az, el into their original sizes
    y = scaled_y * LABEL_SCALE
    return y

if __name__ == "__main__":

    X, Y = load_dataset("owl_data.csv", shuffle=True, seed=42)

    X_train, Y_train, X_val, Y_val, X_test, Y_test = train_val_test_split(X, Y)

    mean, std = fit_scaler(X_train)

    X_train_scaled = apply_scaler(X_train, mean, std)
    X_val_scaled = apply_scaler(X_val, mean, std)
    X_test_scaled = apply_scaler(X_test, mean, std)

    Y_train_scaled = scale_outputs(Y_train)
    Y_val_scaled = scale_outputs(Y_val)
    Y_test_scaled = scale_outputs(Y_test)

    print("Sizes:")
    print(len(X_train), len(X_val), len(X_test))

    print("\nMean:")
    print(mean)

    print("\nStd:")
    print(std)

    print("\nScaled X_train means:")
    print(X_train_scaled.mean(axis=0))

    print("\nScaled X_train std:")
    print(X_train_scaled.std(axis=0))

    print("\nScaled Y_train min:")
    print(Y_train_scaled.min(axis=0))

    print("\nScaled Y_train max:")
    print(Y_train_scaled.max(axis=0))

    print("\nUnscale check:")
    print(np.max(np.abs(unscale_outputs(Y_train_scaled) - Y_train)))