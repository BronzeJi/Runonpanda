import numpy as np


def makepart_constcut(first_band, bandsize, channels):
    """
    Compute ERB-like frequency partitions.

    Parameters:
        first_band : float - Starting frequency
        bandsize   : float - Multiplier for ERB width
        channels   : int   - Number of audio channels

    Returns:
        fpart      : numpy.ndarray - [npart x channels] frequency table
        npart      : int - Number of frequency partitions
    """
    # Start with the first band
    erb_bands = [first_band]
    freq_upper = first_band

    # Iterate until the frequency limit is reached
    while freq_upper < 20000:
        # Standard ERB width formula: 24.7 + (0.108 * f)
        erb_width = 24.7 + 0.108 * freq_upper
        freq_upper = freq_upper + bandsize * erb_width
        erb_bands.append(freq_upper)

    # Convert to numpy array and round values
    erb_bands = np.array(erb_bands).round()

    # Clamp the final frequency to 22kHz (Nyquist-ish)
    erb_bands[-1] = 22000

    # Create the matrix: repmat(erb_bands, 1, channels)
    # In Python, we tile the 1D array to N columns.
    # We use np.tile(erb_bands[:, None], (1, channels)) to make it [N x channels]
    fpart = np.tile(erb_bands[:, np.newaxis], (1, channels))

    # Number of partitions (rows)
    npart = fpart.shape[0]

    return fpart, npart