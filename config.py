import numpy as np


class Config:
    def __init__(self):
        # default config
        self.recording_fs = 192000
        self.slow_n=64
        self.slow_fs=int(round(self.recording_fs/self.slow_n))
        self.fs = 48000
        self.speedOfSound = 343
        self.frame_duration_ms = 0.5
        self.winsize = int(self.frame_duration_ms * self.fs / self.slow_fs *10**(-3)* self.fs) #512#32
        self.fftsize = 2 * self.winsize
        self.hopsize = self.winsize // 2

        # 6. Smoothing parameters (Cycles and frequency limits)
        self.dir_smooth_cycles = 20
        self.dir_smooth_limf = 3000
        self.diff_smooth_cycles = 50
        self.diff_smooth_limf = 10000
        self.gain_smooth_cycles = 200
        self.gain_smooth_limf = 1500

        self.temperature = 20
        self.relativeHumidity = 0.5
        self.headRadius = 0.09
        self.roomSize = [10, 7, 4]
        self.spatialEncoding = 'selfect'
        self.ambiOrder = 3
        self.maxre = True
        self.spatialDecoding = 'binaural'
        self.ls_dirs = default_loudspeakers()

        self.maximumDelay = self.fs
        self.RT60_Low = 2
        self.RT60_High = 0.5

        self.Early_maxImageSourceOrder = 3
        self.Early_MaximumDelay = self.fs

        self.Late_numberOfDelays = 8
        self.Late_feedbackMatrix = np.ones(self.Late_numberOfDelays)
        self.Late_MaximumDelay = self.fs



def get_ls(azis,eles):

    # Convert degrees to radians
    ls_azi_rad = np.deg2rad(azis)
    ls_ele_rad = np.deg2rad(eles)

    # Convert spherical to Cartesian
    ls_x = np.cos(ls_ele_rad) * np.cos(ls_azi_rad)
    ls_y = np.cos(ls_ele_rad) * np.sin(ls_azi_rad)
    ls_z = np.sin(ls_ele_rad)

    ls_positions = np.stack((ls_x, ls_y, ls_z), axis=-1)

    return ls_positions


def default_loudspeakers():
    """
    Define a default loudspeaker layout consisting of concentric rings
    and a top speaker (Voice of God). Returns positions in Cartesian coordinates.

    Output:
        ls_positions: np.ndarray of shape [num_ls, 3]
    """
    layer_num = [1, 12, 8, 8]
    layer_ele = [90, 0, 45, -45]

    azis = []
    eles = []

    for num, ele in zip(layer_num, layer_ele):
        azi = np.linspace(0, 360 - 360 / num, num)
        el = np.full_like(azi, ele)
        azis.append(azi)
        eles.append(el)

    ls_azi = np.concatenate(azis)
    ls_ele = np.concatenate(eles)

    # Convert degrees to radians
    ls_azi_rad = np.deg2rad(ls_azi)
    ls_ele_rad = np.deg2rad(ls_ele)

    # Convert spherical to Cartesian
    ls_x = np.cos(ls_ele_rad) * np.cos(ls_azi_rad)
    ls_y = np.cos(ls_ele_rad) * np.sin(ls_azi_rad)
    ls_z = np.sin(ls_ele_rad)

    ls_positions = np.stack((ls_x, ls_y, ls_z), axis=-1)

    return ls_positions
