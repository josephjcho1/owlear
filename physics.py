#this is file that simulates the physics of the sound.
#it will be responsible for creating the dataset for training the neural network

#for the 3d coords
#   x axis is right, y axis is forward, and z axis is upward
#   azimuth (0, directly in front), (90, right side), (-90, left side)

import numpy as np

FS = 96000 #sampling rate, samples per sec
C = 343 #speed of sound in air, m/s
EAR_SEP = 0.06 #separation of ears estimated for an owl, m
DIST = 2 #distance from head to sound source, m
DURATION = 0.02 #duration of one 'rustle', s
TILT = 20 #tilt of ears where right tilts up left tilts down, degrees
SHARPNESS = 2 #how strongly ear alignment to sound source affects volume (how directional ears are)
NOISE = 0.05 #background noise added to each ear

MAX_LAG = int(np.ceil(EAR_SEP / C * FS)) + 2
#biggest possible time difference between ears in samples, including 2 sample as error margin

def direction(az, el):
    az = np.radians(az)
    el = np.radians(el)

    x = np.cos(el) * np.sin(az)
    y = np.cos(el) * np.cos(az)
    z = np.sin(el)

    return np.array([x, y, z])







if __name__ == "__main__":

    result = direction(20, 25)
    print(result)
