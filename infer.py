#this is the file where the owl actually can infer for never seen before data
#it will use the weights from the brain created in neural_network.py

import numpy as np
import matplotlib.pyplot as plt

from physics import hear, cues
from neural_network import forward, apply_scaler, unscale_outputs, load_dataset, train_val_test_split

def load_brain(file_path):
#loads the saved brain and rebuilds the params dict
    data = np.load(file_path)
    params = {
        "w1" : data["w1"],
        "w2" : data["w2"],
        "b1" : data["b1"],
        "b2" : data["b2"]
    }
    mean, std = data["mean"], data["std"]
    
    return params, mean, std

def predict_direction(x, params, mean, std):
#takes in the raw cues and predicts the direction in degrees
    x = apply_scaler(x, mean, std)
    scaled_y, _ = forward(x, params)
    y_pred = unscale_outputs(scaled_y)

    return y_pred

def evaluate(y_pred, y_true):
#measures how wrong owl is in degrees
    error = y_pred - y_true
    mae = np.mean(np.abs(error), axis=0) #mean absolute error
    ang_error = np.sqrt(np.sum(error ** 2, axis=1))

    results = {
        "az_mae" : mae[0],
        "el_mae" : mae[1],
        "ang_mean" : np.mean(ang_error),
        "ang_median" : np.median(ang_error),
        "ang_max" : np.max(ang_error)
    }
    
    return results

def locate_sound(az, el, params, mean, std):
#uses all previous UDFs to allow owl to hear new sound and locate it
    left, right = hear(az, el)
    cue = cues(left, right)
    cue.reshape(1, 2)
    estimate = predict_direction(cue, params, mean, std)

    return cue, estimate

def plot_predictions(y_pred, y_true):
#plots predicted vs true angles
    fig, ax = plt.subplots(1, 2)

    ax[0].scatter(y_true[:, 0], y_pred[:, 0], s=15)
    ax[0].plot([-90, 90], [-90, 90], "k--")
    ax[0].set_aspect("equal")
    ax[0].set_title("Azimuth")
    ax[0].set_xlabel("True Azimuth")
    ax[0].set_ylabel("Predicted Azimuth")
    ax[0].grid(True)

    ax[1].scatter(y_true[:, 1], y_pred[:, 1], s=15)
    ax[1].plot([-60, 60], [-60, 60], "k--")
    ax[1].set_aspect("equal")
    ax[1].set_title("Elevation")
    ax[1].set_xlabel("True Elevation")
    ax[1].set_ylabel("Predicted Elevation")
    ax[1].grid(True)

    plt.tight_layout()
    plt.savefig("test_predictions.png")
    plt.show()
