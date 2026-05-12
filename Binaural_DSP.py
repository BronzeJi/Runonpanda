import numpy as np
import sofar as sf
from scipy.signal import lfilter, resample_poly

from hrirsDiffuseFieldEQ import hrirsDiffuseFieldEQ
from BlockConvolver_DSP import BlockConvolverDSP
from DSP import DSP


def sph2cart(azimuth, elevation, r=1):
    x = r * np.cos(elevation) * np.cos(azimuth)
    y = r * np.cos(elevation) * np.sin(azimuth)
    z = r * np.sin(elevation)
    return np.column_stack((x, y, z))




class BinauralDSP(DSP):
    def __init__(self, config):
        self.winsize = config.winsize
        self.num_src = self.winsize//2+1
        self.doa_azi = None
        self.doa_ele = None
        self.numberOfInputs = self.num_src
        self.numberOfOutputs = 2
        self.dirac_freqs = np.fft.rfftfreq(config.fftsize, d=1.0 / config.fs)[::2]

        # # Load SOFA data
        # self.sofa_data = sf.read_sofa('FABIAN_HRIR_measured_HATO_0.sofa')
        # self.num_hrir = self.sofa_data.get_dimension('M')
        # self.hrirs = self.sofa_data.Data_IR
        # self.fs = self.sofa_data.Data_SamplingRate

        # === 1. Load HRTF SOFA file (already in TF form) ===
        self.sofa_data = sf.read_sofa('fabian_hato0_hrtf.sofa')  # your converted file
        assert self.sofa_data.GLOBAL_SOFAConventions == 'SimpleFreeFieldHRTF', \
            "Expected SimpleFreeFieldHRTF convention"
        self.num_hrtf= self.sofa_data.get_dimension('M')
        self.hrtf_freqs=self.sofa_data.N
        # Real + Imaginary parts stored separately in SOFA → combine into complex
        hrtf_complex = self.sofa_data.Data_Real + 1j * self.sofa_data.Data_Imag         # shape: (M, 2, N_freq) — directions × ears × frequency bins
        self.hrtf=hrtf_complex

        # # Convert HRIR positions to Cartesian coordinates
        self.hrtf_positions = sph2cart(
            np.deg2rad(self.sofa_data.SourcePosition[:, 0]),
            np.deg2rad(self.sofa_data.SourcePosition[:, 1])
        )
        # Smoothing state (initialized to zero, updated by smooth())
        self.h_L_smooth = np.zeros(self.num_src, dtype=complex)
        self.h_R_smooth = np.zeros(self.num_src, dtype=complex)
        # # Compute diffuse field EQ
        # grid_weights = np.ones(self.num_hrir) * (4 * np.pi / self.num_hrir)
        # diff_eq_taps = hrirsDiffuseFieldEQ(self.hrirs, True, grid_weights)

        # # Apply diffuse equalization
        # for j in range(self.sofa_data.get_dimension('R')):
        #     for k in range(self.num_hrir):  # Loop over HRIRs
        #         x = self.hrirs[k, j, :].astype(np.float64)
        #         b = diff_eq_taps.astype(np.float64)
        #         self.hrirs[k, j, :] = lfilter(b, [1.0], x, axis=0)

        # # Initialize convolvers
        # if self.num_src:
        #     self.convolver_left = BlockConvolverDSP(self.blockSize, self.numberOfInputs, self.hrirs.shape[2])
        #     self.convolver_right = BlockConvolverDSP(self.blockSize, self.numberOfInputs, self.hrirs.shape[2])
        #     self.checkConfig()

        self.freq_indices, self.freq_weights = self._build_freq_lookup()

    def set_doa(self, azi, ele):
        """
        azi, ele: (num_src,) per-bin direction estimates (radians)
        Builds a (num_src, 2) complex HRTF array by combining DOA + freq lookup.
        """
        assert azi.shape == (self.numberOfInputs,)
        assert ele.shape == (self.numberOfInputs,)
        self.doa_azi = azi
        self.doa_ele = ele
        # --- Nearest HRTF direction per DirAC bin ---
        idx_hrtf = self.nearestPoint(azi, ele)                  # (num_src,)
        h_L = self.hrtf[idx_hrtf[:, None],          # (num_src, 1) broadcast
                          0,                           # left ear
                          self.freq_indices]           # (num_src, 3)
        h_R= self.hrtf[idx_hrtf[:, None],
                          1,                           # right ear
                          self.freq_indices]

        # --- Hanning-weighted average over the 3 freq bins ---
        self.h_L = np.sum(h_L * self.freq_weights, axis=1)    # (num_src,)
        self.h_R = np.sum(h_R * self.freq_weights, axis=1)

    def nearestPoint(self, azi, ele):
        assert azi.shape == ele.shape
        doa_cart = sph2cart(np.deg2rad(azi), np.deg2rad(ele))
        dot = doa_cart @ self.hrtf_positions.T
        idx_hrtf = np.argmax(dot, axis=1)
        # print(f"azi range: {azi.min():.1f}° to {azi.max():.1f}°")
        # print(f"idx_hrir: unique count = {len(np.unique(idx_hrtf))}, values: {np.unique(idx_hrtf)[:5]}...")
        return idx_hrtf

    def smooth(self, alpha):
        """
        One-pole temporal smoothing of the per-bin HRTFs.
        Call this after set_doa() but before process().

        alpha: scalar in [0, 1], OR array of shape (num_src,) for per-bin smoothing.
               Closer to 1 = more smoothing (slower reactions).
               Closer to 0 = less smoothing (faster reactions).
        """
        # Broadcast scalar alpha to array if needed
        #print(f"alpha = {alpha}")
        if np.isscalar(alpha):
            alpha = np.full(self.num_src, alpha)
        else:
            assert alpha.shape == (self.num_src,), \
                f"alpha must be scalar or shape ({self.num_src},)"

        # Blend current HRTFs with previous smoothed state
        self.h_L_smooth = alpha * self.h_L_smooth + (1.0 - alpha) * self.h_L
        self.h_R_smooth = alpha * self.h_R_smooth + (1.0 - alpha) * self.h_R

        # Overwrite H_L/H_R with smoothed values so process() uses them
        self.h_L = self.h_L_smooth.copy()
        self.h_R = self.h_R_smooth.copy()

    def direction(self, ndiff_sqrt):
        """
        Apply the directional amplitude weight to the (smoothed) HRTFs.
        Call this after smooth() but before process().

        ndiff_sqrt: array of shape (num_src,), real-valued
                    = sqrt(1 - diffuseness) per DirAC bin
                    Scales the directional component's amplitude:
                      1.0 → fully directional (no attenuation)
                      0.0 → fully diffuse (bin is silenced)
        """
        assert ndiff_sqrt.shape == (self.num_src,), \
            f"ndiff_sqrt must be shape ({self.num_src},), got {ndiff_sqrt.shape}"

        self.h_L = self.h_L * ndiff_sqrt
        self.h_R = self.h_R * ndiff_sqrt

    def reset_smooth(self):
        """Reset smoothing state — useful when starting a new audio stream."""
        self.h_L_smooth = np.zeros(self.num_src, dtype=complex)
        self.h_R_smooth = np.zeros(self.num_src, dtype=complex)

    def interpolate(self):
        """
        Interpolate the per-bin HRTFs (H_L, H_R) from DirAC resolution (num_src bins)
        to full signal-spectrum resolution (winsize+1 bins) by zero-padding the IR in time.
        Call this after direction() and before process().

        After this call, self.H_L and self.H_R have shape (winsize+1,) instead of (num_src,).
        """
        filterspec = np.stack([self.h_L, self.h_R], axis=1)  # (num_src, 2)
        n_chan = filterspec.shape[1]  # 2
        hopsize = filterspec.shape[0] - 1  # e.g. 16 for 17 bins
        winsize = hopsize * 2  # 32

        # 1. Rebuild full-length spectrum with conjugate symmetry
        upper_half = np.conj(np.flipud(filterspec[1:hopsize, :]))
        full_spec = np.vstack((filterspec, upper_half))  # (2*hopsize, n_chan)

        # 2. IFFT → impulse response (real-valued for real IR)
        filter_imp = np.real(np.fft.ifft(full_spec, axis=0))

        # 3. Circular shift: move the impulse response center to the middle of the buffer
        filter_imp = np.roll(filter_imp, -hopsize, axis=0)

        # 4. Zero-pad to double the length (interpolates in frequency domain)
        filter_imp_padded = np.vstack((filter_imp, np.zeros((winsize, n_chan))))

        # 5. FFT back to frequency
        int_filterspec_full = np.fft.fft(filter_imp_padded, axis=0)

        # 6. Keep positive half (including Nyquist) → length winsize+1
        int_filterspec = int_filterspec_full[:winsize + 1, :]  # (winsize+1, 2)

        # Overwrite H_L and H_R with the interpolated versions
        self.h_L = int_filterspec[:, 0]  # (winsize+1,) complex
        self.h_R = int_filterspec[:, 1]

    def interpolateFilterSpec_freqdomain(self):
        """
        Pure frequency-domain interpolation: linear interp on magnitude and unwrapped phase.
        NOT bit-equivalent to the MATLAB sinc interpolation, but simpler and usually
        perceptually close for smooth filters like HRTFs.
        """
        # Stack L/R into a (num_src, 2) array so the reference impl pattern applies
        filterspec = np.stack([self.h_L, self.h_R], axis=1)  # (num_src, 2)
        hopsize = filterspec.shape[0] - 1
        winsize = hopsize * 2
        nChan = filterspec.shape[1]

        x_old = np.arange(hopsize + 1)
        x_new = np.linspace(0, hopsize, winsize + 1)

        out = np.zeros((winsize + 1, nChan), dtype=complex)
        mag = np.abs(filterspec)  # (17, 2)
        phase = np.unwrap(np.angle(filterspec), axis=0)  # (17, 2)
        # np.interp only does 1D — use a compact comprehension or stack
        mag_new = np.stack([np.interp(x_new, x_old, mag[:, c]) for c in range(mag.shape[1])], axis=1)
        phase_new = np.stack([np.interp(x_new, x_old, phase[:, c]) for c in range(phase.shape[1])], axis=1)
        out = mag_new * np.exp(1j * phase_new)  # (winsize+1, 2)
        self.h_L = out[:, 0]
        self.h_R = out[:, 1]

    def process(self, in_spec):
        """
        Frequency-domain binaural rendering.

        in_spec: (num_src,) complex — source spectrum (e.g., W channel)
                 OR (num_src, C) if multi-channel input

        Returns: (num_src, 2) complex — binaural spectrum per bin
        """
        # Handle both (num_src,) and (num_src, C) inputs
        if in_spec.ndim == 1:
            source = in_spec                                    # (num_src,)
        else:
            source = in_spec[:, 0]                              # take first channel

        expected_len = self.winsize + 1
        assert in_spec.shape[0] == expected_len, \
            f"Expected {expected_len} bins, got {in_spec.shape[0]}"

        out_spec = np.zeros((self.winsize+1, 2), dtype=complex)
        out_spec[:, 0] = source * self.h_L
        out_spec[:, 1] = source * self.h_R
        return out_spec


    def _build_freq_lookup(self):
        """
        For each DirAC frequency, find the nearest HRTF frequency bin,
        take it plus its two neighbors (sequential triplet),
        and apply Hanning weights.

        Returns:
            indices: (num_src, 3) int — HRTF bin indices (sequential)
            weights: (num_src, 3) float — normalized Hanning weights
        """
        n_dirac = self.num_src
        n_hrtf = len(self.hrtf_freqs)

        indices = np.zeros((n_dirac, 3), dtype=int)
        weights = np.zeros((n_dirac, 3), dtype=float)

        # 3-point Hanning window: np.hanning(5)[1:4] gives non-zero values
        # Or use the classic definition centered on the middle:
        # hanning(3) = [0, 1, 0] — bad, edges are zero
        # So use a wider window and take the inner 3:
        hann5 = np.hanning(5)  # [0, 0.5, 1.0, 0.5, 0]
        base_weights = hann5[1:4]  # [0.5, 1.0, 0.5]
        base_weights = base_weights / base_weights.sum()  # normalize → [0.25, 0.5, 0.25]

        for i, f_target in enumerate(self.dirac_freqs):
            # Find the single nearest HRTF bin
            nearest = np.argmin(np.abs(self.hrtf_freqs - f_target))

            # Take neighbors, handling edges (clip to valid range)
            if nearest == 0:
                idx = np.array([0, 1, 2])
            elif nearest == n_hrtf - 1:
                idx = np.array([n_hrtf - 3, n_hrtf - 2, n_hrtf - 1])
            else:
                idx = np.array([nearest - 1, nearest, nearest + 1])

            indices[i, :] = idx
            weights[i, :] = base_weights

        return indices, weights