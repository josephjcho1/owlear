#this is the file for the owl's neural network where data is split into training, testing, and validation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_COLS = ["itd_us", "ild_db"]
OUTPUT_COLS = ["az_deg", "el_deg"]
LABEL_SCALE = np.array([90, 60])

N_HIDDEN = 16 #how many neurons in hidden layer
LEARNING_RATE = 0.3
NUM_ITERATIONS = 5000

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
#scales data using the mean and std found in fit_scaler
    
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


def init_params(n_input, n_hidden, n_output, seed):
#creates the weights and biases of the neural network
    np.random.seed(seed)

    w1 = np.random.randn(n_input, n_hidden) * np.sqrt(1 / n_input) #weights between input and hidden layer
    b1 = np.zeros(n_hidden) #biases between input and hidden layer
    w2 = np.random.randn(n_hidden, n_output) * np.sqrt(1 / n_hidden) #weights between hidden and output layer
    b2 = np.zeros(n_output) #biases between hidden and output layer

    params = {
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2
    }

    return params

def forward(x, params):
#passes inputs through hidden layer and returns predictions
    w1 = params["w1"]
    b1 = params["b1"]
    w2 = params["w2"]
    b2 = params["b2"]

    z1 = x @ w1 + b1 #basically z = x * w + b but all 16 neurons done at once
    a1 = np.tanh(z1)
    y_hat = a1 @ w2 + b2

    return y_hat, a1

def compute_loss(y_hat, y):
#gets the loss through mean of (prediction - true answer)^2 which is mean squared error
    loss = np.mean((y_hat - y) ** 2)

    return loss

def compute_loss_and_grads(x, y, params):
#runs forward pass and measures the loss and computes every gradient
    w1 = params["w1"]
    b1 = params["b1"]
    w2 = params["w2"]
    b2 = params["b2"]

    y_hat, a1 = forward(x, params)
    loss = compute_loss(y_hat, y)
    dY = 2 * (y_hat - y) / y.size #derivative of mean squared error
    dW2 = a1.T @ dY 
    db2 = dY.sum(axis=0)
    dA1 = dY @ w2.T
    dZ1 = dA1 * (1 - a1 ** 2)
    dW1 = x.T @ dZ1
    db1 = dZ1.sum(axis=0)

    grads = {
        "w1" : dW1,
        "w2" : dW2,
        "b1" : db1,
        "b2" : db2
    }

    return loss, grads

def gradient_check(x, y, params, eps = 1e-5):
#change weight tiny bit to verify gradient found by backpropagation
    _, grads = compute_loss_and_grads(x, y, params)
    max_rel_error = 0

    for key in params:
        for index in np.ndindex(params[key].shape):
            original = params[key][index]
            params[key][index] = original + eps
            probs, _ = forward(x, params)
            loss_plus = compute_loss(probs, y)

            params[key][index] = original - eps
            probs, _ = forward(x, params)
            loss_minus = compute_loss(probs, y)

            params[key][index] = original
            numerical = (loss_plus - loss_minus) / (2 * eps)
            analytic = grads[key][index]

            rel_error = abs(analytic - numerical) / max(abs(analytic) + abs(numerical), 1e-12)

            if rel_error > max_rel_error:
                max_rel_error = rel_error

    return max_rel_error #biggest error found

def train_network(x_train, y_train, x_val, y_val, params, learning_rate, num_iterations):
#trains neural network and records progress
    loss_history = []
    val_loss_history = []

    for i in range(num_iterations):
        loss, grads = compute_loss_and_grads(x_train, y_train, params)
        for key in params:
            params[key] = params[key] - learning_rate * grads[key]

        val_prediction, _ = forward(x_val, params)
        val_loss = compute_loss(val_prediction, y_val)

        loss_history.append(loss)
        val_loss_history.append(val_loss)

        if i % 500 == 0:
            print(f"Iteration {i}, Train Loss: {loss:.4f}, Val Loss: {val_loss:.4f}")

    return params, loss_history, val_loss_history

def plot_training(loss_history, val_loss_history):
#plots the learning curve
    iterations = range(len(loss_history))
    fig, ax = plt.subplots()
    ax.plot(iterations, loss_history, label="Training Loss", color="red")
    ax.plot(iterations, val_loss_history, label="Validation Loss", color="blue")
    ax.set_title("Training Progress")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_yscale("log") #loss decreases in orders of magnitudes so log scale is used to better visualize that
    ax.legend()
    ax.grid(True)
    plt.savefig("training_progress.png")
    
def save_brain(file_path, params, mean, std):
#saves the trained weights/mean/std
    np.savez(file_path, w1=params["w1"], b1=params["b1"], w2=params["w2"], b2=params["b2"], mean=mean, std=std)








if __name__ == "__main__":
    a