import numpy as np
import pyfftw

import os
import pickle
from pathlib import Path


def normalize(img: np.ndarray, dtype=np.uint8):
    diff = img.max() - img.min()
    if diff == 0:
        return np.zeros(img.shape, dtype=dtype)

    res = img - img.min()
    res *= 255 if dtype == np.uint8 else 65535
    res //= diff
    return res.astype(dtype)


def phase_shift(image):
    res = image.copy().astype(np.complex64)
    res[0::2, 0::2] *= -1
    res[0::2, 1::2] *= 1j
    res[1::2, 0::2] *= -1j
    return res

def build_bicubic_kernel(n=4, a=-0.5):
    def cubic_weight(x, a=-0.5):
        x = np.abs(x)
        if x <= 1.0:
            return (a + 2) * (x**3) - (a + 3) * (x**2) + 1.0
        elif x < 2.0:
            return a * (x**3) - 5 * a * (x**2) + 8 * a * x - 4 * a
        return 0.0
    
    max_dist = n//2 - 0.5

    distances_x = np.abs(
        np.linspace(-max_dist, max_dist, n, endpoint=True))
    distances_y = np.abs(
        np.linspace(-max_dist, max_dist, n, endpoint=True))

    distances_x /= len(distances_x) / 4
    distances_y /= len(distances_y) / 4

    x_1d = np.array([cubic_weight(d, a) for d in distances_x])
    y_1d = np.array([cubic_weight(d, a) for d in distances_y])

    x_1d /= np.sum(x_1d)
    y_1d /= np.sum(y_1d)

    return np.outer(y_1d, x_1d)

class OptimizedConvolution:
    def __init__(self, shape, kernel, num_threads=1, simd_aligned=True, cache_dir=Path.home()/'.phy_cache'):
        self.num_threads = num_threads
        self.simd_aligned = simd_aligned
        self.cache_dir = cache_dir

        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

        self._cache = {}
        self.kernel = self._fft(self.pad_kernel(kernel, shape))
        
        self._load_wisdom()

    def pad_kernel(self, kernel, shape):
        kh, kw = kernel.shape
        padded_kernel = np.zeros(shape, dtype=np.float64)
        padded_kernel[:kh, :kw] = kernel

        padded_kernel = np.roll(padded_kernel, -(kh//2), axis=0)
        padded_kernel = np.roll(padded_kernel, -(kw//2), axis=1)
        return padded_kernel

    def _get_or_create_cache(self, shape):
        if shape in self._cache:
            return self._cache[shape]

        N_y, N_x = shape

        arr = pyfftw.empty_aligned(
            (N_y, N_x),
            dtype=np.complex128,
            n=pyfftw.simd_alignment if self.simd_aligned else 1
        )

        # Create FFT plans with best effort for speed
        fft_plan = pyfftw.FFTW(
            arr,
            arr,
            axes=(0, 1),
            direction='FFTW_FORWARD',
            flags=['FFTW_MEASURE'],
            threads=self.num_threads
        )

        ifft_plan = pyfftw.FFTW(
            arr,
            arr,
            axes=(0, 1),
            direction='FFTW_BACKWARD',
            flags=['FFTW_MEASURE'],
            threads=self.num_threads
        )
        self._save_wisdom()

        self._cache[shape] = {
            'fft_plan': fft_plan,
            'ifft_plan': ifft_plan,
            'arr': arr,
            'shape': shape
        }

        return self._cache[shape]

    def _fft(self, im):
        cache = self._get_or_create_cache(im.shape)

        arr = cache['arr']

        arr.real = im.real
        arr.imag = im.imag

        return cache['fft_plan']().copy()

    def __call__(self, im):
        cache = self._get_or_create_cache(im.shape)

        arr = cache['arr']

        arr.real = im.real
        arr.imag = im.imag

        cache['fft_plan']()

        np.multiply(arr, self.kernel, out=arr)

        return cache['ifft_plan']().copy()

    def _save_wisdom(self):
        wisdom = pyfftw.export_wisdom()
        wisdom_path = os.path.join(self.cache_dir, "fftw_wisdom.pkl")
        with open(wisdom_path, 'wb') as f:
            pickle.dump(wisdom, f)
        print(f"Cache successfully persisted to {self.cache_dir}")

    def _load_wisdom(self):
        wisdom_path = os.path.join(self.cache_dir, "fftw_wisdom.pkl")
        if os.path.exists(wisdom_path):
            try:
                with open(wisdom_path, 'rb') as f:
                    wisdom = pickle.load(f)
                pyfftw.import_wisdom(wisdom)
                print("FFTW Wisdom successfully loaded from disk.")
            except Exception as e:
                print(f"Failed to load wisdom: {e}. Proceeding without it.")

    def _load_kernel_from_disk(self, shape):
        """Helper to fetch a specific kernel size from disk."""
        kernel_path = os.path.join(
            self.cache_dir, f"kernel_{shape[0]}x{shape[1]}.npy")
        if os.path.exists(kernel_path):
            return np.load(kernel_path)
        return None

    def clear_cache(self):
        """Clear cached plans and arrays."""
        self._cache.clear()
