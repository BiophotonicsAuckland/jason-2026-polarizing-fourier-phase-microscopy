# Single-shot Fourier Phase Microscopy using Polarisation Multiplexed Phase Shifting

Real-time single-shot Quantitative Phase Microscopy (QPM) acquisition and phase reconstruction software for a modified common-path Fourier Phase Microscopy (FPM) system integrated into a holographic optical tweezers platform.

---

## Overview

Conventional FPM systems rely on active liquid-crystal spatial light modulators (SLMs) to sequentially step the phase of the unscattered reference beam, bottlenecking acquisition speed (typically 2.5–12.5 Hz) and introducing inter-frame motion artefacts.

This project replaces the active SLM with a passive **spatially partitioned polariser film** and a **quarter-wave plate (QWP)** at a conjugate Fourier plane, paired with a **LUCID Triton TRI050S-PC** microgrid polarisation camera (2448×2048 raw pixels / 1224×1024 superpixels, up to 22 FPS). Four phase-shifted interferograms ($0^\circ, 45^\circ, 90^\circ, 135^\circ$) are spatially multiplexed into each $2 \times 2$ superpixel and captured in a single snapshot.

### Processing Pipeline

1. **Acquisition**: Raw polarized frames (`Mono8` / `Mono16`, cropped to a `1024×1024` active ROI by default) are streamed from the LUCID camera via the Arena SDK (`src/adapters/camera.py`).
2. **Complex Demultiplexing**: Each $2 \times 2$ superpixel is multiplied by complex phase factors $(1, i, -1, -i)$ via `phase_shift()` (`src/utils/image_processing.py`) so that orthogonal intensity differences $(I_1 - I_3)$ and $(I_2 - I_4)$ can be interpolated simultaneously.
3. **Fourier-Domain Interpolation**: Spatial demosaicing is performed via convolution with a $4 \times 4$ bicubic kernel (`build_bicubic_kernel()`) in the frequency domain using `pyFFTW` (`OptimizedConvolution` with SIMD alignment, multithreading, and FFTW wisdom caching in `~/.phy_cache/`), producing the complex interpolated field $u(x, y)$.
4. **Object Phase Reconstruction**: Using the unscattered reference background intensity $|E_u|^2$ (calibrated from an out-of-focus frame and stored as `gamma.tiff`), the object phase is reconstructed as:
   $$\phi(x, y) = \arctan\left(\frac{\text{Im}[u(x, y)]}{|E_u|^2 + \text{Re}[u(x, y)]}\right)$$

---

## Project Structure

```text
.
├── config.template.yaml          # Default camera & save directory configuration
├── docker-compose.yaml           # Docker setup with USB & X11 forwarding
├── Dockerfile                    # Ubuntu 22.04 + Arena SDK + Python venv image
├── entrypoint.sh                 # Arena SDK environment variables
├── requirements.txt              # Python dependencies
├── Project Report.pdf            # Full Physics 715 report
└── src/
    ├── main.py                   # Application entry point
    ├── adapters/
    │   └── camera.py             # LucidCamera wrapper around arena_api
    ├── core/
    │   └── config.py             # Pydantic YAML configuration manager
    ├── ui/
    │   └── acquire_and_display.py # PyQt6 + pyqtgraph live GUI, capture & recording
    └── utils/
        └── image_processing.py   # Complex phase shifting, bicubic kernel, pyFFTW convolution
```

---

## Installation

### Prerequisites

- Python 3.10+
- **LUCID Vision Labs Arena SDK** from [LUCID Downloads Hub](https://thinklucid.com/downloads-hub/)
- A connected LUCID polarisation camera (e.g., Triton TRI050S-PC)

### Local Setup (Linux)

1. Install the Arena SDK (to `/opt/ArenaSDK_Linux_x64`) and export the runtime environment variables from `entrypoint.sh`:
   ```bash
   source entrypoint.sh
   ```
2. Install Python dependencies from the repository root:
   ```bash
   pip install -r requirements.txt
   ```

### Local Setup (Windows 10/11)

1. Download and install the **Arena SDK for Windows 10/11** from [https://thinklucid.com/downloads-hub/](https://thinklucid.com/downloads-hub/). The installer configures the required GenICam/Arena runtime environment automatically.
2. Create and activate a Python 3.10+ virtual environment, then install the dependencies from the repository root:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Run the application from PowerShell:
   ```powershell
   $env:PYTHONPATH = "src"
   python src\main.py
   ```

### Docker Setup

The included `Dockerfile` and `docker-compose.yaml` configure Ubuntu 22.04 with the Arena SDK, Python virtual environment, USB device passthrough, and X11 forwarding:

```bash
docker compose up
```

---

## Configuration

The application by default loads the configurations from `config.template.yaml` from the project root which should be kept unchanged. If custom configurations are needed, one can copy `config.template.yaml` as `config.yaml` then update the configurations on the new file, in which the application automatically loads if it finds it.

- **Background Reference (`gamma.tiff`)**: Object phase and $\beta$ modes (keys `7`, `8`, `9`) require `gamma.tiff` inside `image_save_dir` representing the unscattered reference intensity $|E_u|^2$. `gamma.tiff` could be obtained by taking an out-of-focus image from "***Intensity sum*** (Num 6)" and rename the image to `gamma.tiff`. 

---

## Usage

Run the GUI from the `src/` directory (or with `PYTHONPATH=src`):

```bash
## in root directory
PYTHONPATH=src python src/main.py
## in /src
python main.py
```

### Keyboard Controls

| Key | Action / Display Mode |
| --- | --- |
| `1` | **Bright Field** — raw superpixel image |
| `2` | **Real $z$** — $\text{Re}[u(x, y)]$ |
| `3` | **Imag $z$** — $\text{Im}[u(x, y)]$ |
| `4` | **Delta $\phi$** — scattered phase $\phi_s(x, y) = \arg[u(x, y)]$ |
| `5` | **Abs $z$** — $\|u(x, y)\|$ |
| `6` | **Intensity sum** — interpolated raw intensity |
| `7` | **Object phase** — $\phi(x, y)$ (requires `gamma.tiff`) |
| `8` | **Object phase (simplified)** — closed-form $\phi(x, y)$ (requires `gamma.tiff`) |
| `9` | **$\beta$** — scattering amplitude ratio (requires `gamma.tiff`) |
| `P` | Capture current frame as `.tiff` in `image_save_dir` |
| `V` | Start / stop `.avi` video recording (`XVID`) in `image_save_dir` |
