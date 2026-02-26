import numpy as np


def interpolate_filter_spec(filterspec):
    """
    Interpolates the filter spectrum to double the resolution.

    Parameters:
        filterspec : np.ndarray [hopsize+1 x n_chan]

    Returns:
        int_filterspec : np.ndarray [winsize+1 x n_chan]
    """
    n_chan = filterspec.shape[1]
    # hopsize is the number of bins - 1 in the input spec
    hopsize = filterspec.shape[0] - 1
    winsize = hopsize * 2

    # 1. Reconstruct full spectrum and get Impulse Response via IFFT
    # MATLAB: [filterspec; conj(filterspec(end-1:-1:2,:))]
    # This creates the conjugate symmetry required for a real-valued IFFT
    upper_half = np.conj(np.flipud(filterspec[1:hopsize, :]))
    full_spec = np.vstack((filterspec, upper_half))

    filter_imp = np.real(np.fft.ifft(full_spec, axis=0))

    # 2. Circular shift (MATLAB: [filterimp(hopsize+1:end,:); filterimp(1:hopsize,:)] )
    # This is equivalent to np.roll by hopsize samples
    filter_imp = np.roll(filter_imp, -hopsize, axis=0)

    # 3. Zero-pad to double the length
    # MATLAB: [filterimp; zeros(winsize, nChan)]
    filter_imp_padded = np.vstack((filter_imp, np.zeros((winsize, n_chan))))

    # 4. Transform back to Frequency Domain
    int_filterspec_full = np.fft.fft(filter_imp_padded, axis=0)

    # 5. Keep only the positive frequencies (including Nyquist)
    # The new length is winsize*2, so positive half is (2*winsize)/2 + 1
    int_filterspec = int_filterspec_full[:winsize + 1, :]

    return int_filterspec