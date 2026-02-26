import numpy as np
import pyfar as pf
import sounddevice as sd
import matplotlib.pyplot as plt
import os


x = pf.signals.exponential_sweep_time(
    n_samples=2**16,
    frequency_range=[50, 22050],
    sampling_rate=44100)

ax = pf.plot.time_freq(x)
ax[0].set_title('Exponential sweep excitation signal')
plt.show()

# listen using default output device
#sd.play(x.time.T, x.sampling_rate, blocking=True)

x_padded = pf.dsp.pad_zeros(x, pad_width=1 * x.sampling_rate)
# WATCH YOUR OUTPUT AND INPUT LEVEL, channels settings are for input.
recording = sd.playrec(
    x_padded.time.T, x_padded.sampling_rate, channels=1,
    blocking=True)

y = pf.Signal(recording[:,0].T, x_padded.sampling_rate)
x_reference = pf.Signal(recording.T, x_padded.sampling_rate)

ax = pf.plot.time_freq(y)
ax[0].set_title('Recorded signal response $y$')
plt.show()


#IR
x_inverted = pf.dsp.regularized_spectrum_inversion(x_reference, (55, 21000))
h = y * x_inverted
# plot result
ax = pf.plot.time_freq(h, dB_time=True)
ax[0].set_xlim(0, 1)
ax[0].set_title('Measured impulse response and transfer function')
plt.show()

# apply high-pass to reject out of band noise
h_processed = pf.dsp.filter.butterworth(h, 8, 40, 'highpass')
# window to reduce impulse response length
h_processed = pf.dsp.time_window(
    h_processed, [0, .01, 0.5, 0.6], unit='s', crop='window')

#plot
ax = pf.plot.time_freq(h, dB_time=True, color=[.6, .6, .6], label='raw')
pf.plot.time_freq(h_processed, dB_time=True, label='post-processed')
ax[0].set_xlim(0, .75)
ax[1].legend(loc='lower left')
plt.show()

pf.io.write_audio(
    h_processed,
    os.path.join('resources', 'impulse_response_measurement.wav'),
    'DOUBLE')