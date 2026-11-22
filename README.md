# Multi-Domain Digital Signal Processing (DSP) Project

A collaborative Python project applying core Digital Signal Processing (DSP) concepts across three domains: **1D Mathematical Signals**, **Real Audio**, and **2D Digital Images**.

## 📁 Project Structure
* `data/` — Input audio (`.wav`) and image (`.jpg`) files.
* `results/` — Output figures (`.png`) saved by the notebooks.
* `notebooks/` — Individual Jupyter notebooks for each team member (`01` to `06`).
* `DSP_Full_Project.ipynb` — Master notebook combining all 6 modules for final execution.
* `requirements.txt` — Required Python libraries.

## 👥 Team Roles & Modules

| # | Member | Notebook | Summary of Tasks |
| :--- | :--- | :--- | :--- |
| **1** | **Sama** | `01_sama_dtft.ipynb` | Dual-sinusoid + noise signal generation & manual DTFT calculation. |
| **2** | **Waad** | `02_waad_convolution.ipynb` | Moving average filter, linear convolution, & 1st-order difference equation. |
| **3** | **Mariam** | `03_mariam_audio_analysis.ipynb` | Audio loading, 50/60 Hz interference addition, & spectrum analysis. |
| **4** | **Alaa** | `04_alaa_audio_filtering.ipynb` | 2nd-order Notch Filter (manual coefficients) & audio noise removal. |
| **5** | **Mai** | `05_mai_image_filtering.ipynb` | 2D FFT spectrum & ideal circular Low-Pass / High-Pass image masks. |
| **6** | **Aliaa** | `06_aliaa_image_denoising.ipynb` | Periodic image noise removal via 2D Notch Mask & MSE/PSNR evaluation. |

## 🚀 Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Aliaa-mohamed47/DSP-Project.git
   cd DSP-Project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the project:**
   * Work individually inside your assigned notebook under `notebooks/`.
   * Run `DSP_Full_Project.ipynb` from the project root (**Restart & Run All**) to execute the complete end-to-end pipeline. Make sure `data/` contains `speech_sample.wav` and `original_image.jpg`.
