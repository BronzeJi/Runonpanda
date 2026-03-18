import numpy as np
import pyfar as pf
import sounddevice as sd
import matplotlib.pyplot as plt
import os

import tkinter as tk
from tkinter import messagebox
import soundfile as sfile
from matplotlib.pyplot import figure
from config import Config
import soundfile as sf
from scipy import signal


from DirAC_run_stft import dirac_run_stft, cart2sph_vec
from dirac_init_stft import dirac_init_stft
from get_bformat import encode_to_b_format
from headphone_itd_ild_simulation import headphone_itd_ild_simulation
from matplotlib.animation import FuncAnimation

def runchirp():
    # sd.default.device = [input_id, output_id]
    fs=192000
    fs_out=48000
    fl=21*10**3
    fh=35*10**3
    sig_time=5*10**-3
    record_time=150*10**-3
    sd._terminate()
    sd._initialize()
    sd.default.device = [2, 2]
    plt.close()
    x = pf.signals.exponential_sweep_time(
        n_samples=sig_time * fs,
        frequency_range=[fh, fl],
        sampling_rate=fs)

    """ax = pf.plot.time_freq(x)
    ax[0].set_title('Exponential sweep excitation signal')
    plt.show()"""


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
    # plot to see the signal
    window_length = 512
    hop = 256
    window_overlap_fct = 1 - hop / window_length  # = 0.5

    """for ch in range(0,1):#y_signal.cshape[0]):
        plt.figure(figsize=(8, 4))

        pf.plot.spectrogram(
            y_signal[ch],
            window_overlap_fct=window_overlap_fct,
            window_length=window_length,
            unit="ms",
            cmap="viridis",
        )

        ax = plt.gca()
        fs = y_signal.sampling_rate
        n_samples = y_signal.n_samples
        hop_positions = np.arange(0, n_samples, hop)
        hop_times_ms = hop_positions / fs * 1000

        for t in hop_times_ms:
            ax.axvline(t, color="white", linestyle="--", linewidth=0.8, alpha=0.6)

        plt.title(f"Channel {ch}")
        plt.tight_layout()
        plt.show()"""
    #fl= int(fl*2)
    #fh= int(fh*2)
    y_bandpassed = pf.dsp.filter.butterworth(
        y_signal,
        N=4,
        frequency=[fl, fh],
        btype='bandpass'
    )
    #y=recording[:,2:8]
    x_reference = pf.Signal(recording.T, x_padded.sampling_rate)


    #
    # 4. Generate B-Format Signals (W, X, Y, Z) or do i actually get this??  but in block
    #bw = np.average(y_bandpassed.time.T,axis=1)
    #bw =  y_bandpassed.time.T[:,2]# DOA signal

    #bx = y_bandpassed.time.T[:,2]- y_bandpassed.time.T[:,5]
    #by = y_bandpassed.time.T[:,0]- y_bandpassed.time.T[:,3]
    #bz = y_bandpassed.time.T[:,1]- y_bandpassed.time.T[:,4]
    bw, bx, by, bz = encode_to_b_format(y_bandpassed.time.T)

    # 6. Organize into Pyfar Signal
    # Pyfar expects (channels, samples)
    bfsig_raw = np.vstack([bw, bx, by, bz])
    # Normalize and apply fade-out (last 501 samples)
    bfsig_raw /= (np.max(np.abs(bfsig_raw)) * 3)
    fade = np.linspace(1, 0, 501)
    bfsig_raw[:, -501:] *= fade

    # Create Pyfar Signal Object
    bf_signal = pf.Signal(bfsig_raw, fs)

    config= Config()
    # 7. Define Loudspeaker Directions (9.1 Surround)
    #ls_azimuths = np.array([[ -30.,    0.],[   0.,    0.],[  30.,    0.],    [ -60.,   0.], [  60.,   0.], [-110.,    0.],[ 110.,    0.], [-150.,    0.], [ 150.,    0.]])
    ls_azimuths = np.array([[-30., 0.], [0., 0.], [30., 0.], [-60., 0.], [60., 0.],[-90.,0.],[90.,0.], [-110., 0.], [110., 0.], [-150., 0.], [150., 0.]])

    #lsPositions=config.lsPositions
    #s_azimuths=cart2sph_vec(lsPositions)[:,0:2]


    print(f"B-format signal generated: {bf_signal.n_samples} samples.")
    print(f"Loudspeaker setup defined for {ls_azimuths.size} channels.")

    DirAC_struct = dirac_init_stft(ls_azimuths, fs_out)
    config.blockSize = DirAC_struct['winsize']*2
    # 1. Compute the linear decoding
    #lin_data = (bf_signal.time.T @ DirAC_struct['decodingMtx'].T) / np.sqrt(7)
    # 2. Create PyFar Signal (expects Channels x Samples)
    #lin_sig_2d = pf.Signal(lin_data.T, fs)
    #hp_output = headphone_itd_ild_simulation(lin_sig_2d.time.T, DirAC_struct)
    # 3. Save (soundfile wants Samples x Channels)
    #sfile.write('Bi_rotatingBand.wav', hp_output, fs)

    [LSsig_2D,dir_outsig_bi, DIRsig_2D, DIFFsig_2D, DirAC_struct] = dirac_run_stft(bf_signal.time.T, DirAC_struct)
    sig = pf.Signal(LSsig_2D.T, fs)
    #dirAC_hp_output = headphone_itd_ild_simulation(sig.time.T, DirAC_struct)
    #DIRsig_2D_norm = dirAC_hp_output / (np.max(np.abs(dirAC_hp_output)) + 1e-10)
    #sfile.write('DirAC_Bi_rotatingBand.wav', dirAC_hp_output, fs)
    #peak = np.max(np.abs(dir_outsig_bi))
    #if peak > 0:
    #    DIRsig_2D_norm_bi = dir_outsig_bi / peak
    #DIRsig_2D_norm_bi=dir_outsig_bi
    DIRsig_2D_norm_bi=dir_outsig_bi / (np.max(np.abs(dir_outsig_bi)) + 1e-10)

    sd._terminate()
    sd._initialize()
    sd.default.device = 0,1
    #sd.play(DIRsig_2D_norm, 12000)
    #sd.wait()
    sd.play(DIRsig_2D_norm_bi, 12000)
    sd.wait()
    #sf.write("output_closeright.wav", DIRsig_2D_norm_bi, 12000)

    x = DIRsig_2D_norm_bi

    # if stereo, use one channel
    if x.ndim > 1:
        x = x[:, 0]
    """
    f, t, Sxx = signal.spectrogram(
        x,
        fs=fs,
        window='hann',
        nperseg=256,
        noverlap=128,
        scaling='density',
        mode='magnitude'
    )

    plt.figure(figsize=(10, 4))
    plt.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), shading='gouraud')
    plt.ylabel('Frequency [Hz]')
    plt.xlabel('Time [s]')
    plt.title('Spectrogram')
    plt.colorbar(label='Magnitude [dB]')
    plt.ylim(0, fs / 2)
    plt.tight_layout()
    plt.show()"""


    return DirAC_struct




    #IR
    """x_inverted = pf.dsp.regularized_spectrum_inversion(x_reference, (21000, 31000))
    h = y * x_inverted
    # apply high-pass to reject out of band noise
    h_processed = pf.dsp.filter.butterworth(h, 8, 40, 'highpass')
    # window to reduce impulse response length
    h_processed = pf.dsp.time_window(
        h_processed, [0, .001, 0.5, 0.6], unit='s', crop='window')

    #plot
    ax = pf.plot.time_freq(h, dB_time=True, color=[.6, .6, .6], label='raw')
    pf.plot.time_freq(h_processed, dB_time=True, label='post-processed')
    ax[0].set_xlim(0, .75)
    ax[1].legend(loc='lower left')
    plt.show()
"""



def run_my_code():
    """
    This is where you put the code you want to execute
    when the 'Send' button is pressed.
    """
    try:
        # Example: Replace this with your pyfar/sounddevice logic
        print("Button pressed! Running audio task...")

        """# Simple beep for testing
        fs = 44100
        t = np.linspace(0, 0.5, int(fs * 0.5))
        beep = np.sin(2 * np.pi * 440 * t)

        sd.play(beep, fs)"""
        DirAC_struct=runchirp()

        azi = DirAC_struct["parhistory"][:, :, 0]
        ele = DirAC_struct["parhistory"][:, :, 1]

        # convert to unit sphere
        x = np.cos(np.deg2rad(ele)) * np.cos(np.deg2rad(azi))
        y = np.cos(np.deg2rad(ele)) * np.sin(np.deg2rad(azi))
        z = np.sin(np.deg2rad(ele))

        """fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.set_xlabel('X Label')
        ax.set_ylabel('Y Label')
        ax.set_zlabel('Z Label')

        scat = ax.scatter([], [], [], s=10)

        def update(t):
            scat._offsets3d = (x[t], y[t], z[t])
            ax.set_title(f"time {t}")
            return scat,"""
        fig, ax = plt.subplots()

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_xlabel('X Label')
        ax.set_ylabel('Y Label')

        scat = ax.scatter([], [], s=10)

        def update(t):
            scat.set_offsets(np.column_stack((x[t], y[t])))
            ax.set_title(f"time {t}")
            return scat,

        ani = FuncAnimation(fig, update, frames=x.shape[0], interval=10)
        plt.show()
        #ani.save("python_superhearing_motion64.mp4", fps=12000/64)
        # Feedback for the user
        #messagebox.showinfo("Success", "Audio task completed successfully!")

    except Exception as e:
        messagebox.showerror("Error", f"Something went wrong:\n{e}")


# 1. Create the main window
root = tk.Tk()
root.title("Superhearing Controller")
root.geometry("300x200")

# 2. Add a label
label = tk.Label(root, text="Press to send an ultrasound chirp:", pady=20)
label.pack()

# 3. Add the 'Send' button
# 'command=run_my_code' tells Tkinter which function to trigger
send_button = tk.Button(root,
                        text="SEND",
                        command=run_my_code,
                        bg="blue",
                        fg="white",
                        width=15,
                        height=2)
send_button.pack(pady=10)

# 4. Start the interactive loop
root.mainloop()


