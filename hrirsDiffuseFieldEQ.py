import numpy as np
from scipy.signal import firwin2
from scipy.fft import fft, ifft


def rceps(x):
    """
    Compute the real cepstrum and minimum-phase reconstruction.
    """
    x = np.asarray(x)
    N = len(x)

    # Real cepstrum computation
    spectrum = fft(x)
    mag = np.abs(spectrum)

    # Use a small epsilon to avoid log(0)
    eps = np.finfo(float).eps
    log_mag = np.log(mag + eps)
    xhat = np.real(ifft(log_mag))

    # Minimum-phase windowing
    wn = np.zeros(N)
    if N % 2 == 0:
        wn[0] = 1
        wn[1:N // 2] = 2
        wn[N // 2] = 1
    else:
        wn[0] = 1
        wn[1:(N + 1) // 2] = 2

    cepstrum_mod = wn * xhat
    yhat = np.real(ifft(np.exp(fft(cepstrum_mod))))
    return xhat, yhat


def hrirsDiffuseFieldEQ(hrirs, min_phase=True, grid_weights=None):
    """
    Calculate diffuse field (common transfer function) EQ.

    Parameters:
        hrirs: shape [num_grid, 2, num_taps]
    """
    num_grid, _, num_taps = hrirs.shape
    eps = 1e-30

    if grid_weights is None:
        grid_weights = np.full((num_grid, 1), (4 * np.pi) / num_grid)

    # FFT transform with interpolation for smoother filter design
    nfft = 16 * num_taps
    H = np.fft.fft(hrirs, n=nfft, axis=2)
    Hs = H[:, :, :nfft // 2 + 1]

    # Weighted RMS Average across all positions and L/R channels
    # Havg represents the "common" energy color of the HRTF set
    Havg = np.sqrt(np.sum(grid_weights[:, np.newaxis, np.newaxis] * (np.abs(Hs) ** 2), axis=0) / (4 * np.pi))
    Havg = np.mean(Havg, axis=0)

    # Robust Smoothing (Constant Q / Proportional Bandwidth)
    Havg_smooth = np.zeros_like(Havg)
    Havg_smooth[0] = Havg[0]  # Keep DC

    for b in range(1, nfft // 2 + 1):
        # Window size grows with frequency (e.g., 1/3 octave-ish)
        low_idx = max(int(b * 0.8), 0)
        high_idx = min(int(b * 1.2) + 1, nfft // 2 + 1)
        avg_idx = np.arange(low_idx, high_idx)

        win = np.hanning(len(avg_idx)) + eps
        Havg_smooth[b] = np.sum(win * Havg[avg_idx]) / np.sum(win)

    # Frequency mask (Protecting Low and High end from extreme boosting)
    freq_weight = np.ones(nfft // 2 + 1)
    # Fade in low end (remove DC offset/rumble boost)
    w_lo = np.hanning(nfft // 64 + 1)
    freq_weight[:nfft // 128 + 1] = w_lo[:nfft // 128 + 1]
    # Fade out high end (don't try to EQ air absorption)
    w_hi = np.hanning(nfft // 4)
    freq_weight[-(nfft // 8):] = w_hi[-(nfft // 8):]

    # Frequency weighted inversion with Gain Limiting (Regularization)
    # Prevents boosting deep notches by more than 12dB
    max_boost_db = 12
    limit = 10 ** (-max_boost_db / 20)
    Havg_safe = np.maximum(Havg_smooth, limit * np.max(Havg_smooth))

    Hinv_weighted = freq_weight * (1.0 / Havg_safe) + (1.0 - freq_weight)

    # FIR filter design
    eq_taps = firwin2(num_taps, np.linspace(0, 1, nfft // 2 + 1), Hinv_weighted, window='hamming')

    if min_phase:
        _, eq_taps = rceps(eq_taps)

    return eq_taps


# --- EXAMPLE USAGE ---
if __name__ == "__main__":
    # Simulate some dummy HRIR data: [positions, channels, taps]
    dummy_hrirs = np.random.randn(100, 2, 128)

    # 1. Generate the EQ filter
    eq_filter = hrirsDiffuseFieldEQ(dummy_hrirs)

    # 2. To apply it to your HRIRs (e.g., for your VBAP implementation):
    # You would convolve each HRIR with this single EQ filter.
    equalized_hrirs = np.zeros_like(dummy_hrirs)
    for pos in range(dummy_hrirs.shape[0]):
        for ch in range(2):
            # Use 'same' to keep the length consistent for block processing
            equalized_hrirs[pos, ch, :] = np.convolve(dummy_hrirs[pos, ch, :], eq_filter, mode='same')

    print(f"EQ Filter designed. Shape: {eq_filter.shape}")
    plt.plot(eq_filter)
    plt.title("Diffuse Field EQ Filter Taps")
    plt.show()