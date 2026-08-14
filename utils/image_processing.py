import numpy as np

def normalize(img: np.ndarray, dtype=np.uint8):
    diff = img.max() - img.min()
    if diff == 0:
        return np.zeros(img.shape, dtype=dtype)

    res = img - img.min()
    res *= 255 if dtype==np.uint8 else 65535
    res //= diff
    return res.astype(dtype)