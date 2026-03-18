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
    x_reference = pf.Signal(recording.T, x_padded.sampling_rate)


    #
    # 4. Generate B-Format Signals (W, X, Y, Z)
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
    # 7. Define Loudspeaker Directions (11.1 Surround)
    ls_dirs = np.array([[-30., 0.], [0., 0.], [30., 0.], [-60., 0.], [60., 0.],[-90.,0.],[90.,0.], [-110., 0.], [110., 0.], [-150., 0.], [150., 0.]])

    #lsPositions=config.lsPositions
    #s_azimuths=cart2sph_vec(lsPositions)[:,0:2]

    config.ls_dirs = ls_dirs
    print(f"B-format signal generated: {bf_signal.n_samples} samples.")
    print(f"Loudspeaker setup defined for {ls_dirs.size} channels.")

    DirAC_struct = dirac_init_stft(config)
    config.blockSize = DirAC_struct['winsize']*2 #uniform window size

    [LSsig_2D,dir_outsig_bi, DIRsig_2D, DIFFsig_2D, DirAC_struct] = dirac_run_stft(bf_signal.time.T, DirAC_struct)
    #sig = pf.Signal(LSsig_2D.T, fs)
    DIRsig_2D_norm_bi=dir_outsig_bi / (np.max(np.abs(dir_outsig_bi)) + 1e-10)

    #play out through headphone
    sd._terminate()
    sd._initialize()
    sd.default.device = 0,1
    #sd.play(DIRsig_2D_norm, 12000)
    #sd.wait()
    sd.play(DIRsig_2D_norm_bi, 12000)
    sd.wait()
    #sf.write("output_closeright.wav", DIRsig_2D_norm_bi, 12000)

    return DirAC_struct


def run_my_code(event=None):
    try:
        print("Enter pressed! Running chirp...")
        runchirp()
        print("Done.")

    except Exception as e:
        messagebox.showerror("Error", f"Something went wrong:\n{e}")

# Create main window
root = tk.Tk()
root.title("Superhearing Controller")
root.geometry("300x150")

# Label
label = tk.Label(root, text="Press Enter to send an ultrasound chirp:", pady=20)
label.pack()

# Optional button
send_button = tk.Button(
    root,
    text="SEND",
    command=run_my_code,
    bg="blue",
    fg="white",
    width=15,
    height=2
)
send_button.pack(pady=10)

# Bind Enter key
root.bind("<Return>", run_my_code)

# Start GUI loop
root.mainloop()


