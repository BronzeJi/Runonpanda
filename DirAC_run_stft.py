from scipy.signal.windows import hann
from scipy.signal import oaconvolve

from Binaural_DSP import BinauralDSP, sph2cart
from compute_directional_parameters import compute_directional_parameters
from interpolate_filter_spec import interpolate_filter_spec
from sampling_rate_convention import adapt_spectrum_rate
from updateDirectFilters import update_direct_filters
from update_hrtf_filter import update_hrtf_filters
from updatediffusefilters import update_diffuse_filters
from config import Config,get_ls
import warnings

import numpy as np

def print_bformat_direction(hop_128x4, order="fuma"):
    """
    Estimate and print DOA from a Hann-windowed B-format hop of shape (N, 4).

    Parameters
    ----------
    hop_128x4 : np.ndarray
        Shape (N, 4). Can be real (time-domain) or complex (TF-domain).
    order : str
        "fuma" assumes channel order [W, X, Y, Z]
        "acn"  assumes ACN order [W, Y, Z, X] for FOA (0,1,2,3)

    Prints
    ------
    Azimuth (deg):  -180..180  (0 = +X/front, +90 = +Y/left)
    Elevation (deg): -90..90   (+ = up)
    """
    B = np.asarray(hop_128x4)
    if B.ndim != 2 or B.shape[1] != 4:
        raise ValueError(f"Expected shape (N,4), got {B.shape}")

    # Unpack channels
    if order.lower() == "fuma":
        W, X, Y, Z = B[:, 0], B[:, 1], B[:, 2], B[:, 3]
    elif order.lower() == "acn":
        # FOA ACN: [0,1,2,3] = [W, Y, Z, X]
        W, Y, Z, X = B[:, 0], B[:, 1], B[:, 2], B[:, 3]
    else:
        raise ValueError('order must be "fuma" or "acn"')

    # Active-intensity-like vector (works for real or complex)
    # (If complex, uses Re{W * conj(XYZ)} )
    Ix = np.sum(np.real(W * np.conj(X)))
    Iy = np.sum(np.real(W * np.conj(Y)))
    Iz = np.sum(np.real(W * np.conj(Z)))

    # If signal is extremely small, avoid nonsense angles
    mag = np.sqrt(Ix*Ix + Iy*Iy + Iz*Iz)
    if mag < 1e-12:
        print("Direction undefined (very low energy).")
        return

    az = np.degrees(np.arctan2(Iy, Ix))  # -180..180
    el = np.degrees(np.arctan2(Iz, np.sqrt(Ix*Ix + Iy*Iy)))  # -90..90

    print(f"Azimuth:   {az:.2f}°")
    print(f"Elevation: {el:.2f}°")

def cart2sph_vec(cart):
    """
    Vectorized conversion from Cartesian to spherical coordinates.
    Input:
        cart : [N, 3] array of [x, y, z] or [3] array for single point
    Output:
        sph : [N, 3] array of [azimuth, elevation, radius] or [3] array for single point
    """
    # Ensure input is 2D array
    cart = np.asarray(cart)
    if cart.ndim == 1:
        cart = cart.reshape(1, -1)

    x = cart[:, 0]
    y = cart[:, 1]
    z = cart[:, 2]

    az = np.arctan2(y, x)
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    elev = np.arcsin(z / r)

    sph = np.column_stack((az, elev, r))

    return sph

def fft_filter_multichannel(filt, signal):
    """
    Applies a multichannel filter matrix to a multichannel signal.
    filt:   [Filter_Length x Channels]
    signal: [Samples x Channels]
    """
    # Ensure inputs are numpy arrays
    filt = np.asarray(filt)
    signal = np.asarray(signal)

    n_chan_sig = signal.shape[1]
    n_chan_filt = filt.shape[1]

    if n_chan_sig != n_chan_filt:
        raise ValueError(f"Channel mismatch! Signal has {n_chan_sig}, Filter has {n_chan_filt}")

    out = np.zeros_like(signal)

    for i in range(n_chan_sig):
        # Extract 1D signal and 1D filter for this specific channel
        sig_col = signal[:, i]
        filt_col = filt[:, i]

        # Apply convolution
        filtered_chan = oaconvolve(sig_col, filt_col, mode='full')

        # Truncate to match original signal length
        out[:, i] = filtered_chan[:len(signal)]

    return out

def dirac_run_stft(insig,binauralizer, dirac_struct):
    """
    Run-time processing of 2D or 3D virtual-microphone STFT DirAC.

    Parameters:
        insig        : np.ndarray [Samples x Channels] (B-format)
        dirac_struct : dict with STFT settings and decoding matrix
    """
    l_insig = insig.shape[0]
    n_in_chan = insig.shape[1]
    n_out_chan = dirac_struct['nOutChan']

    # STFT settings
    winsize = dirac_struct['winsize']
    hopsize = winsize // 2
    fftsize = 2 * winsize

    # Number of hops
    n_hop = int(np.ceil(l_insig / hopsize)) + 2

    # Zero-pad at beginning and end (matching MATLAB's buffer)
    pad_start = np.zeros((hopsize, n_in_chan))
    pad_end = np.zeros((n_hop * hopsize - l_insig - hopsize, n_in_chan))
    insig_padded = np.vstack((pad_start, insig, pad_end))

    # Allocate output arrays
    total_len = insig_padded.shape[0] + fftsize
    dir_outsig = np.zeros((total_len, n_out_chan))
    # Window (Hann window padded to fftsize)
    window = hann(winsize, sym=False)
    window = np.pad(window, (0, winsize), 'constant')
    window = window[:, np.newaxis]  # [fftsize x 1] for broadcasting
    parhistory = []  # list of frames


    # Main STFT loop
    for idx in range(0, (n_hop - 1) * hopsize, hopsize):
        # 1. Select input frame and apply window
        # MATLAB idx+(1:winsize) becomes idx : idx+winsize
        frame = insig_padded[idx: idx + winsize, :]
        in_frame_sig = np.vstack((frame, np.zeros((winsize, n_in_chan))))#zero padding
        in_frame_sig *= window

        #print(f"index{idx}")
        #print_bformat_direction(in_frame_sig)
        # 2. FFT (RFFT is more efficient for real signals)
        in_frame_spec_unsrc = np.fft.rfft(in_frame_sig, n=fftsize, axis=0)
        in_frame_spec=in_frame_spec_unsrc
        # # 2.5 src resampling by zeropadding/truncation # tricky as the alpha need to be defined at the begining acordin to the winsize.
        # in_frame_spec, fftsize_for_processing = adapt_spectrum_rate(
        #     in_frame_spec_unsrc,
        #     current_fs=dirac_struct["slow_fs"],
        #     target_fs=dirac_struct["fs"],
        #     current_fftsize=fftsize
        # )

        # 3. Parameter estimation
        pars, dirac_struct = compute_directional_parameters(in_frame_spec[::2, :], dirac_struct)
        parhistory.append(pars)  # pars shape: (freq, params)

        # 4. Filter estimation
        update_hrtf_filters(pars, dirac_struct, binauralizer)
        dir_out_frame_spec=binauralizer.process(in_frame_spec) #todo, the inframespec signal should be mono

        # 5. Overlap-add reconstruction (IFFT)
        # Reconstruct full spectrum for complex IFFT
        def build_full_spec(spec):
            upper = np.conj(np.flipud(spec[1:-1, :]))
            return np.vstack((spec, upper))
        dir_out_frame_sig = np.real(np.fft.ifft(build_full_spec(dir_out_frame_spec), axis=0))
        # Add to output buffers
        dir_outsig[idx: idx + fftsize, :] += dir_out_frame_sig

    dirac_struct["parhistory"] = np.stack(parhistory, axis=0)
    # Remove delays
    dir_outsig = dir_outsig[hopsize:, :]
    # 9. Final truncation to original length
    start_idx = hopsize
    end_idx = hopsize + l_insig
    dir_sig_final = dir_outsig[start_idx:end_idx, :]

    return dir_sig_final, dirac_struct