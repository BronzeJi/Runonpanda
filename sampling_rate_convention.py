import warnings
import numpy as np


def adapt_spectrum_rate(spec, current_fs, target_fs, current_fftsize):
    """
    Resample a spectrum to a different effective sample rate.
    - if target_fs > current_fs: zero-pad bins (upsample equivalent)
    - if target_fs < current_fs: truncate bins above target Nyquist (downsample)

    Non-integer ratios produce a warning but proceed with rounding.

    Returns: (new_spec, new_fftsize)
    """
    if target_fs == current_fs:
        return spec, current_fftsize

    if target_fs > current_fs:
        print("Upsampling to matach dirac")
        ratio = target_fs / current_fs
        if not float(ratio).is_integer():
            warnings.warn(
                f"Non-integer upsample ratio {ratio:.4f} "
                f"({target_fs} / {current_fs}). Result will be approximate.",
                stacklevel=2
            )

        new_fftsize = int(round(current_fftsize * ratio))
        if new_fftsize % 2 != 0:
            warnings.warn(
                f"new_fftsize ({new_fftsize}) is odd; rounding up to even.",
                stacklevel=2
            )
            new_fftsize += 1

        n_target_bins = new_fftsize // 2 + 1
        n_pad = n_target_bins - spec.shape[0]
        pad_shape = (n_pad,) + spec.shape[1:]
        new_spec = np.vstack([spec, np.zeros(pad_shape, dtype=spec.dtype)])
        return new_spec, new_fftsize

    else:
        print("Downsampling to matach dirac")
        ratio = current_fs / target_fs
        if not float(ratio).is_integer():
            warnings.warn(
                f"Non-integer downsample ratio {ratio:.4f} "
                f"({current_fs} / {target_fs}). Result will be approximate.",
                stacklevel=2
            )

        new_fftsize = int(round(current_fftsize / ratio))
        if new_fftsize % 2 != 0:
            warnings.warn(
                f"new_fftsize ({new_fftsize}) is odd; rounding up to even.",
                stacklevel=2
            )
            new_fftsize += 1

        n_keep = new_fftsize // 2 + 1
        return spec[:n_keep, ...], new_fftsize