import numpy as np
from scipy.signal import firwin

from makepart_constcut import makepart_constcut


def compute_decorrelators(n_out_chan, fs):
    """
    Creates decorrelation filters using band-dependent random delays.
    Translation of computeDecorrelators.m
    """
    decor_delay = 1500  # Matching original code
    order = 3000
    length = 1024 * 8

    max_del_ms = 80
    min_del_ms = 3

    # Convert to samples
    max_del_n = int(np.round(max_del_ms / 1000 * fs))
    min_del_n = int(np.round(min_del_ms / 1000 * fs))

    # Ensure delays don't exceed buffer length minus filter order
    max_del_n = min(max_del_n, length - (order + 1))

    # Frequency bands (Requires makepart_constcut translation)
    # fpart is [n_bands x n_out_chan]
    f_part, n_part = makepart_constcut(200, 2, n_out_chan)

    # Normalized cutoffs for firwin (0 to 1, where 1 is Nyquist)
    cutoff_norm = f_part / (fs / 2)
    cycle_n = fs / f_part

    # Initialize decorrelation filter bank
    decor_filt = np.zeros((length, n_out_chan))

    for ch in range(n_out_chan):
        # 1. Design Band-pass filters for this channel
        # We use a temporary array to store band signals before summing
        h_sum = np.zeros(length)

        # Calculate random delays for each band
        delays = np.zeros(n_part, dtype=int)
        delays[0] = np.random.randint(min_del_n, max_del_n + 1)

        for i in range(n_part):
            # --- Filter Design ---
            if i == 0:
                # Lowpass for the first band
                h_band = firwin(order + 1, cutoff_norm[i, ch], pass_zero='lowpass')
            else:
                # Bandpass for subsequent bands
                # Ensure cutoff is within (0, 1)
                low = cutoff_norm[i - 1, ch]
                high = min(cutoff_norm[i, ch], 0.99)
                h_band = firwin(order + 1, [low, high], pass_zero='bandpass')

            # --- Delay Logic ---
            if i > 0:
                cycles = 0.5 * (i + 1) * (i + 1) + 1  # +1 to match 1-based index logic
                del_change = cycle_n[i - 1, ch] * np.round(np.random.rand() * cycles * 2 - cycles)

                current_delay = delays[i - 1] + del_change
                delays[i] = int(np.clip(current_delay, min_del_n, max_del_n))

            # --- Summing ---
            # Place the filter kernel into the total impulse response at the calculated delay
            d = delays[i]
            h_sum[d: d + len(h_band)] += h_band

        decor_filt[:, ch] = h_sum

    return decor_filt, decor_delay