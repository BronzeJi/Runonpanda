import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.cm as cm
import matplotlib.colors as mcolors

def db2mag(db):
    # convert decibels to linear magnitude
    # PROVIDED %
    return 10 ** (db / 20)


def mag2db(mag):
    # convert linear magnitude to decibels
    # PROVIDED %
    return 20 * np.log10(mag)


def m2smp(m, speed_of_sound, fs):
    # convert meter to samples
    # PROVIDED %
    return (m / speed_of_sound) * fs


def cart2sph_vec(cart):
    """
    Vectorized conversion from Cartesian to spherical coordinates.
    Supports both 2D (x, y) and 3D (x, y, z) input.

    Args:
        cart (np.ndarray): [N, 2] or [N, 3] array of [x, y] or [x, y, z]
                          or [2] or [3] array for single point

    Returns:
        np.ndarray: [N, 3] array of [azimuth, elevation, radius] or [3] array for single point
    """
    # Ensure input is 2D array
    cart = np.asarray(cart)
    if cart.ndim == 1:
        cart = cart.reshape(1, -1)

    x = cart[:, 0]
    y = cart[:, 1]

    # Handle 2D case (no z-coordinate)
    if cart.shape[1] == 2:
        z = np.zeros_like(x)
    else:
        z = cart[:, 2]

    az = np.arctan2(y, x)
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)

    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        elev = np.arcsin(z / r)
        elev = np.where(r == 0, 0, elev)

    sph = np.column_stack((az, elev, r))

    return sph


def sph2cart_vec(sph):
    """
    Vectorized conversion from spherical to Cartesian coordinates.

    Args:
        sph (np.ndarray): [N, 3] array of [azimuth, elevation, radius] or [3] array for single point

    Returns:
        np.ndarray: [N, 3] array of [x, y, z] or [3] array for single point
    """
    # Ensure input is 2D array
    sph = np.asarray(sph)
    if sph.ndim == 1:
        sph = sph.reshape(1, -1)

    azi = sph[:, 0]
    ele = sph[:, 1]
    r = sph[:, 2]

    x = r * np.cos(ele) * np.cos(azi)
    y = r * np.cos(ele) * np.sin(azi)
    z = r * np.sin(ele)

    cart = np.column_stack((x, y, z))

    return cart


def project(azi_ele):
    """Hammer-Aidhof projection"""
    azi, ele = azi_ele[:, 0], azi_ele[:, 1]

    proj = lambda x,y: np.column_stack((-np.cos(y) * np.sin(x / 2), 0.5 * np.sin(y))) / np.tile(np.sqrt(1 + np.cos(y) * np.cos(x / 2)), (2,1)).T

    return proj(np.mod(azi + np.pi, 2*np.pi) - np.pi, ele)


def draw_grid():
    linegray = 0.7
    azi_grid = np.deg2rad(np.array([0, 30, 60, 90, 120, 150, 180, -30, -60, -120, -150, -90, 179.9]))
    ele_grid = np.deg2rad(np.array([-60, -30, 0, 30, 60]))

    for azi in azi_grid:
        ele = np.linspace(-np.pi/2, np.pi/2, 50)
        xy = project(np.column_stack((np.full_like(ele, azi), ele)))
        # draw grid with low z-order so it stays behind markers
        ax = plt.gca()
        ax.plot(xy[:, 0], xy[:, 1], '--', color=[linegray]*3, zorder=0)
        ax.text(xy[25, 0], 0, f"{np.degrees(azi):.0f}", fontsize=8, color=[linegray]*3, zorder=0)

    for ele in ele_grid:
        azi = np.linspace(-np.pi, np.pi, 50)
        xy = project(np.column_stack((azi, np.full_like(azi, ele))))
        ax = plt.gca()
        ax.plot(xy[:, 0], xy[:, 1], '--', color=[linegray]*3, zorder=0)
        ax.text(0, xy[25, 1], f"{np.degrees(ele):.0f}", fontsize=8, color=[linegray]*3, zorder=0)

def plot_doa_srir(p_in, doa_in, dyn, fs=48000, title=None):
    num_signals = p_in.shape[1] if p_in.ndim > 1 else 1
    doa_cart = sph2cart_vec(doa_in) #rad as input

    plt.figure()
    # ensure axis-based ordering works and grid is placed below markers
    ax = plt.gca()
    ax.set_axisbelow(True)
    draw_grid()
    plt.axis('equal')
    plt.axis('off')
    eps=1e-12

    p_in = p_in / np.max(np.abs(p_in))
    p_db = np.maximum(20 * np.log10(np.abs(p_in)+eps) + dyn, 0)

    phi_circle = np.linspace(0, 2 * np.pi, 100)
    x_circle, y_circle = np.cos(phi_circle), np.sin(phi_circle)

    for i_signal in range(num_signals):
        if num_signals > 1:
            doa = np.tile(doa_cart[i_signal, :], (p_in.shape[0], 1))
        else:
            doa = doa_cart

        for i_draw in range(p_db.shape[0]):
            if p_db[i_draw, i_signal] > 0:
                azi_ele = cart2sph_vec(doa[i_draw, :])[0, 0:2]
                xy = project(azi_ele.reshape(1, -1))
                r = (p_db[i_draw, i_signal] / dyn) ** 2 * 0.05
                # draw markers with higher z-order so they appear above the grid
                ax.fill(xy[0, 0] + r * x_circle, xy[0, 1] + r * y_circle, color='k', alpha=0.8, zorder=3)

    if title:
        plt.title(title)

    plt.show()


def plot_doa_srir_animated(parhistory, dyn=40, fs=48000,
                           interval=50, save_path=None):
    """
    Animate DOA estimates frame-by-frame.

    parhistory: np.ndarray, shape (n_frames, n_bins, 4) — (azi_deg, ele_deg, energy, diffuseness)
    dyn:        dynamic range in dB
    fs:         sample rate (for display only)
    interval:   ms between frames in animation
    save_path:  optional path to save mp4/gif (e.g., 'output.mp4')

    sph2cart_vec, cart2sph_vec, project, draw_grid: pass your existing helpers
    """
    n_frames, n_bins, _ = parhistory.shape
    eps = 1e-12

    # Get all energies and find global max for consistent normalization across frames
    all_energy = parhistory[:, :, 2]
    global_max = np.max(np.abs(all_energy)) + eps

    # Pre-compute all DOAs in radians
    azi_all = np.deg2rad(parhistory[:, :, 0])  # (n_frames, n_bins)
    ele_all = np.deg2rad(parhistory[:, :, 1])

    # Set up figure
    plt.close('all')
    fig = plt.figure(figsize=(12, 7))
    ax = plt.gca()
    ax.set_axisbelow(True)

    # Draw the grid once (static)
    draw_grid()
    plt.axis('equal')
    plt.axis('off')

    # Title that we'll update each frame
    title = ax.set_title("Frame 0")

    # Pre-compute marker shape (circle outline)
    phi_circle = np.linspace(0, 2 * np.pi, 100)
    x_circle, y_circle = np.cos(phi_circle), np.sin(phi_circle)

    # Container for the markers we draw each frame (so we can clear them)
    drawn_markers = []

    def update(frame_idx):
        for marker in drawn_markers:
            marker.remove()
        drawn_markers.clear()

        # Build doa_in for this frame, exactly as the working function expects
        radius = np.ones(n_bins)
        doa_in_frame = np.column_stack([
            azi_all[frame_idx, :],  # azi (whatever units the working function expects)
            ele_all[frame_idx, :],  # ele
            radius
        ])

        # Energy for this frame, shape (n_bins, 1) — same shape as working function
        energy_frame = parhistory[frame_idx, :, 2:3]  # keep 2D

        # Now do EXACTLY what the working function does
        doa_cart = sph2cart_vec(doa_in_frame)

        # Normalize globally (or per-frame — your choice)
        p_in = energy_frame / global_max  # global normalization
        p_db = np.maximum(20 * np.log10(np.abs(p_in) + eps) + dyn, 0)

        num_signals = p_in.shape[1]  # = 1

        for i_signal in range(num_signals):
            if num_signals > 1:
                doa = np.tile(doa_cart[i_signal, :], (p_in.shape[0], 1))
            else:
                doa = doa_cart

            for i_draw in range(p_db.shape[0]):
                if p_db[i_draw, i_signal] > 0:
                    azi_ele = cart2sph_vec(doa[i_draw, :])[0, 0:2]
                    xy = project(azi_ele.reshape(1, -1))
                    r = (p_db[i_draw, i_signal] / dyn) ** 2 * 0.05
                    marker = ax.fill(
                        xy[0, 0] + r * x_circle,
                        xy[0, 1] + r * y_circle,
                        color='k', alpha=0.7, zorder=3
                    )[0]
                    drawn_markers.append(marker)

        title.set_text(f"Frame {frame_idx}/{n_frames - 1}")
        return [title] + drawn_markers

    # Create animation — KEEP THE REFERENCE!
    ani = FuncAnimation(fig, update, frames=n_frames,
                        interval=interval, blit=False)

    # Optionally save
    if save_path:
        if save_path.endswith('.gif'):
            ani.save(save_path, writer='pillow', fps=1000 // interval)
        else:
            ani.save(save_path, writer='ffmpeg', fps=1000 // interval)
        print(f"Saved animation to {save_path}")

    plt.show()

    return ani  # Return so caller can hold the reference!



def plot_doa_overlay_animated(parhistory, window_size=100, step_size=None,
                              start_frame=0, dyn=40, interval=200,
                              cmap='coolwarm', save_path=None,bin_range=None,fs=48000):
    """
    Animate overlapping windows of frames.
    Each animation frame shows window_size DirAC frames overlaid.

    Parameters
    ----------
    parhistory : np.ndarray, shape (n_frames, n_bins, 4)
    window_size : int
        How many DirAC frames to overlay in each animation frame.
    step_size : int or None
        How many frames to advance between animation frames.
        If None, defaults to window_size (non-overlapping windows).
        Set smaller for sliding window with overlap.
    start_frame : int
        Frame index to start from.
    dyn : float
        Dynamic range in dB.
    interval : int
        Milliseconds between animation frames.
    cmap : str
        Colormap for frequency bin coloring.
    save_path : str or None
        Path to save .mp4 or .gif.
    """
    parhistory = np.asarray(parhistory)
    n_total, n_bins, _ = parhistory.shape
    eps = 1e-12

    if step_size is None:
        step_size = window_size  # non-overlapping by default

    if bin_range is None:
        bin_range = (0, n_bins)
    bin_start, bin_end = bin_range

    # Compute window start indices
    window_starts = list(range(start_frame, n_total - window_size + 1, step_size))
    n_animation_frames = len(window_starts)

    if n_animation_frames == 0:
        raise ValueError(
            f"No windows fit. Total frames: {n_total}, start: {start_frame}, "
            f"window: {window_size}"
        )

    print(f"Will animate {n_animation_frames} windows, "
          f"each showing frames [start, start+{window_size})")

    # Global energy normalization for consistent dB scaling across all windows
    all_energy = parhistory[:, :, 2]
    global_max = np.max(np.abs(all_energy)) + eps

    # Setup figure
    plt.close('all')
    fig = plt.figure(figsize=(14, 8))
    ax = plt.gca()
    ax.set_axisbelow(True)
    draw_grid()
    plt.axis('equal')
    plt.axis('off')

    # Colormap setup
    colormap = cm.get_cmap(cmap)

    # Colorbar with frequency labels
    # Compute frequencies of plotted bins
    fftsize = 2 * (n_bins - 1)
    freqs = np.arange(n_bins) * fs / fftsize

    sm = cm.ScalarMappable(cmap=colormap,
                           norm=mcolors.Normalize(vmin=freqs[bin_start],
                                                  vmax=freqs[bin_end - 1]))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='vertical', shrink=0.6, pad=0.02)
    cbar.set_label('Frequency (Hz)', fontsize=10)

    # Pre-compute marker shape
    phi_circle = np.linspace(0, 2 * np.pi, 100)
    x_circle, y_circle = np.cos(phi_circle), np.sin(phi_circle)

    # Title that updates each animation frame
    title = ax.set_title("...")

    # Container for markers (we'll clear and redraw each animation frame)
    drawn_markers = []

    def update(anim_frame_idx):
        for marker in drawn_markers:
            marker.remove()
        drawn_markers.clear()

        win_start = window_starts[anim_frame_idx]
        win_end = win_start + window_size

        for frame_idx in range(win_start, win_end):
            azi_frame = parhistory[frame_idx, :, 0]
            ele_frame = parhistory[frame_idx, :, 1]
            energy_frame = parhistory[frame_idx, :, 2]

            p_normalized = energy_frame / global_max
            p_db = np.maximum(20 * np.log10(np.abs(p_normalized) + eps) + dyn, 0)

            if not np.any(p_db > 0):
                continue

            for i_bin in range(bin_start, bin_end):
                if p_db[i_bin] > 0:
                    # MATCH THE WORKING FUNCTION: do the sph → cart → sph roundtrip
                    sph = np.array([[azi_frame[i_bin], ele_frame[i_bin], 1.0]])
                    doa_cart_pt = sph2cart_vec(sph)
                    azi_ele = cart2sph_vec(doa_cart_pt[0])[0, 0:2]
                    xy = project(azi_ele.reshape(1, -1))

                    r = (p_db[i_bin] / dyn) ** 2 * 0.05

                    # Adjust color mapping to span only the bin range
                    color_value = (i_bin - bin_start) / max(bin_end - bin_start - 1, 1)
                    color = colormap(0.3 + 0.7 * color_value)   # avoid white end

                    marker = ax.fill(
                        xy[0, 0] + r * x_circle,
                        xy[0, 1] + r * y_circle,
                        color=color, alpha=0.5, zorder=3
                    )[0]
                    drawn_markers.append(marker)

        title.set_text(f"Frames {win_start}–{win_end - 1} "
                       f"(window {anim_frame_idx + 1}/{n_animation_frames})")


        return [title] + drawn_markers

    # Create animation — keep reference!
    ani = FuncAnimation(fig, update, frames=n_animation_frames,
                        interval=interval, blit=False)

    if save_path:
        if save_path.endswith('.gif'):
            ani.save(save_path, writer='pillow', fps=1000 // interval)
        else:
            ani.save(save_path, writer='ffmpeg', fps=1000 // interval)
        print(f"Saved animation to {save_path}")

    plt.show()
    return ani