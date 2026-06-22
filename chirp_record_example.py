import numpy as np
import pyfar as pf
import sounddevice as sd
from scipy.signal import resample_poly
from fractions import Fraction
from config import Config

from DirAC_run_stft import dirac_run_stft, cart2sph_vec
from dirac_init_stft import dirac_init_stft
from get_bformat import encode_to_b_format


import numpy as np
import matplotlib.pyplot as plt
import pyfar as pf

from utils import plot_doa_srir, plot_doa_srir_animated, plot_doa_overlay_animated


# ===== Listen / save =====

# pf.io.write_audio(combined, 'chirp_with_echo.wav')   # uncomment to save

# Optional: play through speakers


def runchirp():
    # sd.default.device = [input_id, output_id]
    plt.close('all')
    config = Config()
    fs=config.recording_fs
    fs_out=config.fs
    fl=21*10**3
    fh=35*10**3

    sig_time=5*10**-3
    record_time=150*10**-3

    #
    #
    #
    sd._terminate()
    sd._initialize()
    sd.default.device = [0, 0]
    #plt.close()
    x = pf.signals.exponential_sweep_time(
        n_samples=sig_time * fs,
        frequency_range=[fh, fl],
        sampling_rate=fs)

    x_padded = pf.dsp.pad_zeros(x, pad_width=int(record_time * x.sampling_rate))
    # WATCH YOUR OUTPUT AND INPUT LEVEL, channels settings are for input.
    # raise NotImplementedError()# input channel 10
    recording = sd.playrec(
        x_padded.time.T, x_padded.sampling_rate, channels=10,
        blocking=True)
    # raise NotImplementedError() # input channel average ??
    #recording_upsampled = signal.resample_poly(recording, up=2, down=1, axis=0)
    #y_signal = pf.Signal(recording_upsampled[:,2:8].T, x_padded.sampling_rate) #channel 2-7
    y_signal = pf.Signal(recording[:, 2:8].T, x_padded.sampling_rate)

    #pf.io.write_audio(y_signal, "y_signalcloseright.wav")
    y_bandpassed = pf.dsp.filter.butterworth(
        y_signal,
        N=4,
        frequency=[fl, fh],
        btype='bandpass'
    )
    #y=recording[:,2:8]
    #x_reference = pf.Signal(recording.T, x_padded.sampling_rate)

    # 4. Generate B-Format Signals (W, X, Y, Z)
    bw, bx, by, bz = encode_to_b_format(y_bandpassed.time.T)
    # plt.figure(1)
    # pf.plot.spectrogram(pf.Signal(bw,fs),
    #                     # pyfar arguments
    #                     window_overlap_fct=0.75,
    #                     window_length=2 ** 9,
    #                     unit="ms",
    #                     # matplotlib arguments
    #                     cmap="viridis",
    #                     )
    # plt.show()

    # 6. Organize into Pyfar Signal
    # Pyfar expects (channels, samples)
    bfsig_raw = np.vstack([bw, bx, by, bz])
    # Normalize and apply fade-out (last 501 samples)
    bfsig_raw /= (np.max(np.abs(bfsig_raw)) * 3)
    #
    # #save
    # np.savez(
    #     "./recordings/bfsig_close_right_right.npz",
    #     bfsig_raw=bfsig_raw,
    #     raw_recording=recording,  # save raw mic data too — lets you re-filter later
    #     fs=x_padded.sampling_rate,
    #     fl=fl,
    #     fh=fh,
    #     sig_time=sig_time,
    #     record_time=record_time,
    # )
    # print("Saved bfsig_close_right_back.npz")
    # import numpy as np
    #
    # data = np.load("./recordings/bfsig_close_right_left.npz")
    # bfsig_raw = data["bfsig_raw"]
    # fs = int(data["fs"])
    # fl = float(data["fl"])
    # fh = float(data["fh"])

    ratio=config.fs/config.slow_fs
    frac = Fraction(ratio).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    bfsig_raw_48k = resample_poly(bfsig_raw, up=up, down=down, axis=-1, window=('kaiser', 14.0))
    #
    # plt.figure(1)
    pf.plot.spectrogram(
        pf.Signal(bfsig_raw[0,:],config.recording_fs),
        window_overlap_fct=0.75,
        window_length=2**9,
        unit="ms",
        cmap="viridis",
    )
    plt.gca().set_ylim(20000, 50000)


    # Create Pyfar Signal Objectn
    bf_signal = pf.Signal(bfsig_raw_48k, fs_out)
    plt.figure(2)
    pf.plot.spectrogram(pf.Signal(bfsig_raw_48k[0,:], fs_out),
                        # pyfar arguments
                        window_overlap_fct=0.75,
                        window_length=2 ** 9,
                        unit="ms",
                        # matplotlib arguments
                        cmap="viridis",
                        )
    plt.show()

    DirAC_struct,binauralizer = dirac_init_stft(config)
    [DIRsig_bi, DirAC_struct] = dirac_run_stft(bf_signal.time.T, binauralizer, DirAC_struct)# diffuse has been changed to dir bi
    plt.plot(DIRsig_bi)
    plt.show()
    print(f"Window length:{config.winsize}")

    # Build the input Signal with a sampling rate
    DIRsig_bi_signal = pf.Signal(DIRsig_bi.T, fs_out)  # assumes DIRsig_bi is (channels, samples) or 1-D

    DIRsig_bi_bandpassed = pf.dsp.filter.butterworth(
        DIRsig_bi_signal,
        N=4,
        frequency=[fl / config.slow_n, fh / config.slow_n],
        btype='bandpass',
    )

    # DIRsig_bi_bandpassed is a pf.Signal; .time has shape (n_channels, n_samples)
    # Channel 0
    # plt.figure(4)
    # pf.plot.spectrogram(
    #     DIRsig_bi_bandpassed[0],
    #     window_overlap_fct=0.75,
    #     window_length=config.winsize,
    #     unit="ms",
    #     cmap="viridis",
    # )
    # plt.gca().set_ylim(20, 5000)
    #
    # # Channel 1
    # plt.figure(5)
    # pf.plot.spectrogram(
    #     DIRsig_bi_bandpassed[1],
    #     window_overlap_fct=0.75,
    #     window_length=config.winsize,
    #     unit="ms",
    #     cmap="viridis",
    # )
    # plt.gca().set_ylim(20, 5000)
    #
    # plt.show()

    parhistory = DirAC_struct['parhistory']  # or DirAC_struct.parhistory depending on your structure
    n_frames, n_bins, _ = parhistory.shape
    bin_idx = 5 #frequency
    doa_in = np.column_stack([
        np.deg2rad(parhistory[:, bin_idx, 0]),
        np.deg2rad(parhistory[:, bin_idx, 1]),
        np.ones(n_frames),
    ])
    p_in = parhistory[:, bin_idx, 2]  # energy
    plot_doa_srir(p_in[:,np.newaxis], doa_in, dyn=40, fs=fs, title=f"Bin {bin_idx}")

    # Flatten frames × bins into a single time axis
    azi_flat = np.deg2rad(parhistory[:, :, 0].flatten())  # (n_frames * n_bins,)
    ele_flat = np.deg2rad(parhistory[:, :, 1].flatten())
    energy_flat = parhistory[:, :, 2].flatten()
    # As a single "moving" source
    radius = np.ones(len(azi_flat))
    doa_in = np.column_stack([azi_flat, ele_flat, radius])
    p_in = energy_flat
    plot_doa_srir(p_in[:,np.newaxis], doa_in, dyn=40, fs=fs,
                  title="All DOA estimates (frame × bin)")

    parhistory_slice=parhistory[1000:,:,:]
    ani = plot_doa_srir_animated(parhistory_slice, dyn=20, interval=50)
    plt.show()

    ani = plot_doa_overlay_animated(
        parhistory,
        start_frame=1000,
        window_size=10,
        step_size=10,  # advance by 100 → no overlap
        dyn=30,
        interval=500,  # 200 ms between windows = 5 fps
        bin_range=(2, 7),
        cmap='plasma'
    )
    plt.show()


    sd._terminate()
    sd._initialize()
    sd.default.device = 2,1 #headphone
    sd.play(DIRsig_bi_bandpassed.time.T, fs)
    sd.wait()
    #sd.play(DIRsig_2D_norm, 12000)
    #sd.wait()
    #sf.write("output_closeright.wav", DIRsig_2D_norm_bi, 12000)

    # Azimuth
    # plt.figure(6)
    # plt.imshow(parhistory[:, :, 0].T, aspect='auto', origin='lower')
    # plt.colorbar()
    # plt.title('Azimuth / 3D case')
    # plt.xlabel('Time frame')
    # plt.ylabel('Freq bin')
    #
    # # Elevation
    # plt.figure(7)
    # plt.imshow(parhistory[:, :, 1].T, aspect='auto', origin='lower')
    # plt.colorbar()
    # plt.title('Elevation / 3D case')
    # plt.xlabel('Time frame')
    # plt.ylabel('Freq bin')
    #
    # # Diffuseness
    # plt.figure(8)
    # plt.imshow(parhistory[:, :, 3].T, aspect='auto', origin='lower')
    # plt.colorbar()
    # plt.title('Diffuseness / 3D case')
    # plt.xlabel('Time frame')
    # plt.ylabel('Freq bin')
    #
    # plt.show()
    return DirAC_struct


def run_my_code():
    try:
        print("Enter pressed! Running chirp...")
        runchirp()
        print("Done.")
    except Exception as e:
        print(f"Error: {e}")


while True:
    user_input = input("Press Enter to send an ultrasound chirp, or type q to quit: ")
    if user_input.lower() == "q":
        print("Exiting.")
        break

    run_my_code()


