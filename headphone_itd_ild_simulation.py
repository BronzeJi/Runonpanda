import numpy as np


def headphone_itd_ild_simulation(ls_sig, dirac_struct):
    """
    Simulation of headphone reproduction with simple ITD + cardioid ILD model.

    Parameters:
        ls_sig       : numpy array [samples, n_loudspeakers]
        dirac_struct : dictionary containing:
                        'fs'      : sampling rate
                        'ls_dirs' : loudspeaker directions [n_ls, 2] (azi, elev) in degrees

    Returns:
        hp_sig       : Stereo headphone signal [samples, 2]
    """
    fs = dirac_struct['fs']
    ls_dirs = np.array(dirac_struct['ls_dirs'])
    n_samples, n_ls = ls_sig.shape

    # Allocate output (same length as original input)
    hp_sig = np.zeros((n_samples, 2))

    # Define padding amount (100 samples as per MATLAB code)
    pad_len = 100
    # Add zero padding to the input signals to prevent index out of bounds during delay
    ls_sig_padded = np.vstack((ls_sig, np.zeros((pad_len, n_ls))))

    # ITD adjustment parameters: max ITD/2 in samples
    # 0.35ms is roughly half the max human ITD
    init_delay = 0.00035 * fs

    for i in range(n_ls):
        # 1. Compute Azimuth in Radians
        azi_deg = ls_dirs[i,]
        azi_rad = np.deg2rad(azi_deg)

        # 2. Compute ITDs (Delays in samples)
        # Rounding to nearest integer for sample indices
        delay_l = int(np.round((np.sin(-azi_rad) + 1) * init_delay))
        delay_r = int(np.round((np.sin(azi_rad) + 1) * init_delay))

        # 3. Apply ILD (Simple cardioid shadowing model)
        # Left ear is most sensitive to signals at +90 deg, Right at -90 deg
        gain_l = (1 + np.sin(azi_rad)) / 2.0
        gain_r = (1 + np.sin(-azi_rad)) / 2.0

        # 4. Add delayed and level-adjusted signal to output
        # We slice the padded signal starting from the delay offset
        # and take n_samples to keep the output length consistent.
        hp_sig[:, 0] += ls_sig_padded[delay_l: delay_l + n_samples, i] * gain_l
        hp_sig[:, 1] += ls_sig_padded[delay_r: delay_r + n_samples, i] * gain_r

    return hp_sig