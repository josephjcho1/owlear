#this is the file that lets the 'owl' hear sound from known directions, measures cues for each, and saves everything to a file. 
#the produced data will be used to train the neural network and test it

import numpy as np
import matplotlib.pyplot as plt
from physics import hear
from physics import cues

def make_dataset(n):
#make n example data points
    az = np.random.uniform(-90, 90, n) #n numbers spread evenly between -90 and 90
    el = np.random.uniform(-60, 60, n)

    x = [] #input
    for i in range(n):
        left, right = hear(az[i], el[i])
        itd, ild = cues(left, right)
        x.append([itd, ild])

    x = np.array(x)
    y = np.column_stack([az, el])

    return x, y

if __name__ == "__main__":
    np.random.seed(1)
    x, y = make_dataset(2500)
    data = np.column_stack([x, y])
    np.savetxt("owl_data.csv", data, delimiter=",", header="itd_us,ild_db,az_deg,el_deg", comments="", fmt="%.4f")