import numpy as np

from Binaural_DSP import BinauralDSP
from compute_decorrelators import compute_decorrelators
from compute_vmic_dec_mtx import compute_vmic_dec_mtx
from get_gain_table import get_gain_table


def dirac_init_stft(config):
    """
    Python translation of DirAC_init_stft.m.
    Returns a dictionary containing DirAC processing parameters.
    """
    fs = config.fs
    # 1. Sample rate check
    #if fs not in [44100, 48000]:
    #    raise ValueError('Sample rate must be 44.1 or 48 kHz')

    # Initialize the structure as a dictionary
    dirac_struct = {
        'fs': fs,
        'dimension' : 3
    }

    # 2. No use - Determine if 2D or 3D
    #
    n_out_chan = 2 #binaural#ls_dirs.shape[0]
    dirac_struct['nOutChan'] = n_out_chan

    # 3. VBAP tables and decoding matrices
    # These call your previously translated helper functions
    #dirac_struct['VBAPtable'] = get_gain_table(ls_dirs)

    # Virtual microphone supercardioid parameter
    #dir_coeff = (np.sqrt(3) - 1) / 2
    #dirac_struct['decodingMtx'] = compute_vmic_dec_mtx(ls_dirs, dir_coeff)

    # 4. Decorrelators
    #decor_filt, decor_delay = compute_decorrelators(n_out_chan, fs)
    #dirac_struct['decorFilt'] = decor_filt
    #dirac_struct['decorDelay'] = decor_delay

    # 5. STFT parameters
    winsize =  config.winsize#64 #128 #1024
    dirac_struct['winsize'] = winsize

    # 6. Smoothing parameters (Cycles and frequency limits)
    dir_smooth_cycles = config.dir_smooth_cycles
    dir_smooth_limf = config.dir_smooth_limf
    diff_smooth_cycles = config.diff_smooth_cycles
    diff_smooth_limf = config.diff_smooth_limf
    gain_smooth_cycles = config.gain_smooth_cycles
    gain_smooth_limf = config.gain_smooth_limf

    # 7. Compute smoothing coefficients
    # freq vector from 0 to fs/2
    #fs=12000
    freq = np.arange(winsize // 2 + 1) * fs / winsize
    period = 1.0 / np.where(freq == 0, freq[1], freq)  # Avoid division by zero at DC

    # Helper to calculate alpha coefficients
    def compute_alpha(period, cycles, lim_f):
        tau = period * cycles
        alpha = np.exp(-winsize / (2 * tau * fs))
        # Apply frequency limit mask
        mask = freq > lim_f
        if np.any(~mask):
            alpha[mask] = np.min(alpha[~mask])
        return alpha

    # Calculate alpha for diffuseness and direction
    dirac_struct['alpha_diff'] = compute_alpha(period, diff_smooth_cycles, diff_smooth_limf)
    dirac_struct['alpha_dir'] = compute_alpha(period, dir_smooth_cycles, dir_smooth_limf)

    # Calculate alpha for gain and replicate for each output channel(no replicate for bi)
    alpha_gain_base = compute_alpha(period, gain_smooth_cycles, gain_smooth_limf)
    dirac_struct['alpha_gain'] = alpha_gain_base # np.tile(alpha_gain_base[:, np.newaxis], (1, n_out_chan))

    # 8. Directivity factors
    #dirac_struct['inv_q'] = dir_coeff ** 2 + (1 / 3) * (1 - dir_coeff) ** 2
    #q_val = 1.0 / dirac_struct['inv_q']

    #dirac_struct['diffCorrection'] = np.sqrt(q_val) * np.ones((1, n_out_chan))
    #dirac_struct['lsDiffCoeff'] = np.sqrt(1.0 / n_out_chan) * np.ones((1, n_out_chan))

    dirac_struct['parhistory'] = []
    # Initialize smoothing parameters in struct
    dirac_struct['Intensity_smooth'] = 0
    dirac_struct['Intensity_short_smooth'] = 0
    dirac_struct['energy_smooth'] = 0
    dirac_struct['gains_smooth'] = 0
    binauralizer = BinauralDSP(config)
    dirac_struct['slow_fs']=int(round(config.recording_fs/config.slow_n))

    return dirac_struct,binauralizer