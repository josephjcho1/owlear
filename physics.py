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
#returns a unit vector towards direction (az, el)
    az = np.radians(az)
    el = np.radians(el)

    x = np.cos(el) * np.sin(az)
    y = np.cos(el) * np.cos(az)
    z = np.sin(el)

    return np.array([x, y, z])

def one_ear(sound, source, ear_pos, ear_axis, source_dir, length):
#simulates what single ear records when a sound arrives from somewhere in space
    d = np.linalg.norm(source - ear_pos)
    delay = round(d / C * FS)

    recording = np.zeros(length)

    cos_angle = np.dot(source_dir, ear_axis)
    gain = ((1 + cos_angle) / 2) ** SHARPNESS

    sound = sound * gain / d
    recording[delay : delay + len(sound)] = sound
    recording += (np.random.randn(length) * NOISE)

    return recording

def hear(az, el):
#creates a rustle from direction (az, el) and returns what BOTH ears record
    n = int(DURATION * FS)
    sound = np.random.randn(n)

    source_dir = direction(az, el)
    source = DIST * source_dir

    left_pos = np.array([-EAR_SEP / 2, 0, 0])
    right_pos = np.array([EAR_SEP / 2, 0, 0])
    left_axis = direction(0, -TILT)
    right_axis = direction(0, TILT)

    longest_delay = int((DIST + EAR_SEP) / C * FS)
    length = n + longest_delay + 1

    left = one_ear(sound, source, left_pos, left_axis, source_dir, length)
    right = one_ear(sound, source, right_pos, right_axis, source_dir, length)
    
    return left, right

def cues(left, right):
#takes the two ear recordings and measures the owl's two cues (ITD, ILD)
#ITD interaural time diff: time difference between ears
#ILD interaural level difference: intensity/loudness diff between ears
    lags = range(-MAX_LAG, MAX_LAG + 1)
    match = []

    for lag in lags:
        if lag >= 0:
            left_piece = left[lag:]
            right_piece = right[:len(right) - lag]
        else:
            left_piece = left[:lag]
            right_piece = right[-lag:]

        match.append(np.sum(left_piece * right_piece))

    best_position = int(np.argmax(match))
    best_lag = lags[best_position]

    itd = best_lag / FS * 1e6 #in microseconds

    right_energy = np.sum(right ** 2)
    left_energy = np.sum(left ** 2)

    ild = 10 * np.log10(right_energy / left_energy)

    return np.array([itd, ild])




if __name__ == "__main__":

    for az, el in [(90, 0), (-90, 0), (0, 0), (45, 0), (0, 60), (0, -60)]:
        print(az, el, cues(*hear(az, el)))