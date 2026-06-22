import numpy as np

# 1. Define the corrected physical coordinates of your 6 mics
# (Azi, Ele)
mic_coords = np.array([
    [np.pi / 4, np.pi / 4],  # Mic 0: Front-Right Top
    [3 * np.pi / 4, -np.pi / 4],  # Mic 1: Back-Right Bottom
    [0, -np.pi / 4],  # Mic 2: Front-Center Bottom
    [-3 * np.pi / 4, -np.pi / 4],  # Mic 3: Back-Left Bottom
    [-np.pi / 4, np.pi / 4],  # Mic 4: Front-Left Top
    [-np.pi, np.pi / 4]  # Mic 5: Front-Center Top
])


def get_encoding_matrix():
    # Create the 'A' matrix (How each SH component projects onto each mic)
    # Rows = Mics (6), Cols = SH components (W, X, Y, Z)
    A = np.zeros((6, 4))
    for i in range(6):
        azi, ele = mic_coords[i]
        #A[i, 0] = 1.0 / np.sqrt(2)  # W component (SN3D)
        A[i, 0] = 1.0
        A[i, 1] = np.cos(azi) * np.cos(ele)  # X
        A[i, 2] = np.sin(azi) * np.cos(ele)  # Y
        A[i, 3] = np.sin(ele)  # Z

    # The encoding matrix is the Moore-Penrose pseudo-inverse of A
    # This 'decodes' the mic signals back into B-format
    return np.linalg.pinv(A)


def encode_to_b_format(mic_signals):
    """
    mic_signals: (6, samples)
    returns: (4, samples) -> [W, X, Y, Z]
    """
    encoding_matrix = get_encoding_matrix()
    # Matrix multiply: (4x6) * (6xSamples) = (4xSamples)
    b_format = np.dot(encoding_matrix, mic_signals.T)
    return b_format


# for cpp code convertion
if __name__ == '__main__':
    E = get_encoding_matrix()  # shape (4, 6)
    print("static const float kEncMatrix[4][6] = {")
    for row in E:
        vals = ", ".join(f"{v:.8f}f" for v in row)
        print(f"    {{ {vals} }},")
    print("};")
