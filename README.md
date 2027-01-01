# CUDA SVD Clutter Filter for Real-Time Power Doppler Imaging 

A ***GPU-accelerated SVD-based clutter filter*** for **Power Doppler ultrasound imaging** that takes in IQ-beamformed ultrasound data with an arbitrary number of temporal frames with user-configured tissue and noise cutoffs. Implemented and verified on an NVIDIA RTX Blackwell 4000 GPU.

Achieves **7.62× speedup over NumPy** and 1.45× speedup over CuPy for a 193,722 × 200 complex-valued Casorati matrix, with a relative L2 error **below 3.8 × 10⁻⁶** against NumPy. Asynchronous CUDA streaming achieves **a sustained processing period of 32.12 ms per ensemble**, exceeding the simulated 4 kHz PRF acquisition throughput by 1.56× and *demonstrating the feasibility of real-time clutter filtering.*

![Doppler image of 4 vessels](imgs/four_vessels.png)

*<p align="center">Doppler image of 4 blood vessels in a basic phantom, simulated using PyMUST<p>*


**Table of Contents**

- [Clutter filtering background ](#clutter-filtering-background)
- [Singular Value Decomposition (SVD) Clutter Filtering](#singular-value-decomposition-svd-clutter-filtering)
- [Serial vs. streamed execution](#serial-vs-streamed-execution)
- [Benchmarks](#benchmarks)
- [Validation](#validation)
- [More on the system](#more-on-the-system)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Next steps](#next-steps)


## Clutter filtering background

*Some terminology:*
- `Ultrafast ultrasound (UFUS)`: a technique of ultrasound imaging characterized by high frame rate acquisition of data over a specific field-of-view (FOV). Used for measuring small changes in a specific region of the body. 
- `Doppler frequency`: a frequency that is caused by relative motion between an source and observation point
- `Ensemble`: a set of *k* number of UFUS frames -> for example, there can be 20 or 200 ultrasound frames in an ensemble

***Clutter filtering*** is a method of s*eperating blood flow in a sequence of ultrasound images from slow-moving or unwanted (noisy) signals*. It's essential for `Doppler imaging`, which essentially measures how strong and fast blood flow is (Power Doppler) or which direction blood flows in (Color Doppler). An ultrasound image fundamentally represents different substances in the body; the main ones we'll be focusing on are tissue and blood, with noise naturally being a function of imaging.

**Tissue is inherently stationary**; it is meant to uphold the stucture between different parts of the body, so it is solid by nature. Therefore, we can say that *tissue has a lower Doppler frequency*. However, blood is always flowing in our body (would be bad if this is not the case). It moves through vessels at a specific rate, so we can say that *blood has a higher Doppler frequency* relative to tissue.

Keeping this in mind, there are two main methods of clutter filtering:
- `Wall filter`: the traditional approach that uses a high-pass filter to attenuate the low Doppler frequencies that are associated with tissue. Although this can be effective, the line between blood and tissue is not always sharp, so a lot of times, high-pass filtering can also attenuate critical blood flow signal. This filter primarily works temporally since it only considers a change in the frequencies over *k* temporal ultrasound frames.

- `Singular Value Decomposition (SVD) filter`: this approach takes *k* number of temporal ultrasound frames and computes the SVD of the data (more on this below). Essentially, taking the SVD of the data provides both spatial and temporal data to filter from, so the algorithm is more robust, but the computational load is much higher due to non-trivial matrix operations.

## Singular Value Decomposition (SVD) Clutter Filtering

SVD-based clutter filtering exploits the differences in spatial and temporal
coherence between tissue, blood flow, and noise in ultrasound IQ data.

### Mathematical Formulation

Given an ensemble of $N$ beamformed IQ frames, each containing $M$ spatial
pixels, the data is reshaped into a Casorati matrix:

$$
S \in \mathbb{C}^{M \times N}
$$

Applying the reduced singular value decomposition (assuming $M \geq N$):

$$
S = U\Sigma V^H
$$

where:

| Matrix | Dimensions | Physical Interpretation |
|--------|------------|-------------------------|
| $U$ | $M \times N$ | Left singular vectors representing spatial patterns across the ultrasound image. |
| $\Sigma$ | $N \times N$ | Diagonal matrix of singular values representing the strength of each spatiotemporal component. |
| $V$ | $N \times N$ | Right singular vectors representing the temporal behavior of each spatial component across the ensemble. |
| $V^H$ | $N \times N$ | Complex conjugate transpose of the temporal singular vector matrix. |

The singular values are ordered such that:

$$
\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_N \geq 0
$$

The original Casorati matrix can equivalently be expressed as a sum of
rank-one spatiotemporal components:

$$
S = \sum_{i=1}^{N} \sigma_i u_i v_i^H
$$

where $u_i$ describes the spatial distribution, $v_i$ describes the temporal
behavior, and $\sigma_i$ determines the strength of the $i$-th component.

### Clutter Separation

The singular components can generally be separated into three subspaces:

- **Tissue:** Dominant singular components associated with highly coherent,
  high-amplitude tissue echoes.
- **Blood flow:** Intermediate singular components associated with less
  coherent blood flow signals.
- **Noise:** Lower singular components associated with incoherent electronic
  and acoustic noise.

These subspaces may overlap depending on tissue motion, flow velocity,
and signal-to-noise ratio.

By selecting lower and upper singular component thresholds $k_1$ and $k_2$,
the blood flow signal is reconstructed as:

$$
S_{\mathrm{blood}} =
\sum_{i=k_1}^{k_2} \sigma_i u_i v_i^H
$$

### What's the problem with this?

The problem with SVD filtering is that it's very computationally expensive and, in it's purest form, not capable of real-time Doppler imaging. Therefore, there have been a few workaround that have come up involving SVD, since it still is a very powerful clutter filtering tool.

### Randomized SVD (rSVD)

Randomized SVD approximates the dominant singular components by projecting
the Casorati matrix onto a lower-dimensional subspace:

$$
Y = S\Omega, \quad Y = QR, \quad B = Q^H S
$$

Performing SVD on the smaller matrix $B$ reduces computational cost
while preserving the dominant tissue subspace for clutter removal.

**Reference:** Song et al., [Accelerated Singular Value-Based Ultrasound
Blood Flow Clutter Filtering With Randomized Singular Value Decomposition
and Randomized Spatial Downsampling](https://doi.org/10.1109/TUFFC.2017.2665342),
IEEE Transactions on Ultrasonics, Ferroelectrics, and Frequency Control, 2017.

### Block-wise SVD

Instead of decomposing the entire Casorati matrix, the image is divided
into smaller spatial blocks, each undergoing independent SVD:

$$
S_i = U_i\Sigma_i V_i^H
$$

This enables localized clutter rejection with region-specific thresholds
and parallel processing of individual blocks.

### Simplified SVD (sSVD) — Hermitian Eigendecomposition

Rather than directly computing the SVD of the Casorati matrix
$S \in \mathbb{C}^{M \times N}$, sSVD exploits the relationship
between SVD and the temporal Gram matrix.

**MM1 — Gram Matrix Construction**

$$
G = S^H S = V\Sigma^2 V^H
$$

where $G \in \mathbb{C}^{N \times N}$ is Hermitian and positive
semidefinite.

**E1 — Hermitian Eigendecomposition**

$$
G = V\Lambda V^H, \qquad \lambda_i = \sigma_i^2
$$

The eigenvectors of $G$ correspond to the temporal singular
vectors of $S$, eliminating the need for a full SVD.

**MM2 — Blood Subspace Projection**

Let $\beta$ denote the indices of the retained blood flow components.
Using the identity $SV = U\Sigma$:

$$
D = SV_\beta = U_\beta\Sigma_\beta
$$

**Power Doppler Reconstruction**

$$
P(p) = \sum_{i=1}^{|\beta|}|D_{p,i}|^2
$$

For applications requiring the filtered temporal frames, an
additional matrix multiplication (MM3) is performed:

$$
S_{\mathrm{filtered}} = DV_\beta^H
$$

Although sSVD retains the asymptotic complexity of conventional
SVD, $\mathcal{O}(MN^2)$ for $M \gg N$, it primarily relies on
matrix multiplications that are highly parallelizable on GPUs.
Forming the Gram matrix introduces a numerical accuracy trade-off.

**Reference for sSVD:** Pialot et al., [Computationally Efficient SVD Filtering
for Ultrasound Flow Imaging and Real-Time Application to Ultrafast
Doppler](https://doi.org/10.1109/TBME.2024.3479414), IEEE Transactions
on Biomedical Engineering, 2025.

sSVD is especially well suited to GPU acceleration because its dominant computational operations are dense matrix multiplications, with eigendecomposition restricted to a small Hermitian matrix. In contrast, rSVD reduces computational complexity through low-rank approximation but introduces additional orthogonalization and decomposition stages. **This is not to say that one is better than the other**; it's just a matter of choice and preference.


## Serial vs. streamed execution

Time runs left to right (about 2 ms per character).

**Serial** (`init` → `process` → `filter`): each matrix waits for the previous one to finish.

```text
copy     [ upload 1]        [ upload 2]        [ upload 3]
compute             [filt 1]           [filt 2]           [filt 3]
```

**Streamed** (`submit` → `collect`): the next upload overlaps the current filter.

```text
copy     [ upload 1][ upload 2][ upload 3]
compute             [filt 1]   [filt 2]   [filt 3]
```

`filt` = Gram → eigendecomposition → projection → power → copy back.

Streaming raises throughput. It does not shorten the upload or the filtering of an individual matrix.

## Benchmarks

In my case, **I'm using an imaging grid of 498x389 pixels**. Below are the benchmarking results.

### Backend comparison

20 matrices of 193,722 × 200 (`complex64`), 184 modes kept. One warm-up run per backend; input generation is not timed. All times are **means in ms**.

| Backend  | Total (ms) | Speedup vs NumPy | Speedup vs CuPy |
|----------|-----------:|-----------------:|----------------:|
| NumPy    |     297.91 |            1.00× |               – |
| CuPy     |      56.85 |            5.24× |           1.00× |
| CUDA C++ |      39.09 |            7.62× |           1.45× |

#### NumPy stages

| Gram   | Eigh  | Project + PD | Total  |
|-------:|------:|-------------:|-------:|
| 129.43 | 30.48 |       138.00 | 297.91 |

#### GPU stages

| Backend  | Init + H2D | Gram + Eigh | Filter + D2H | Total |
|----------|-----------:|------------:|-------------:|------:|
| CuPy     |      37.26 |        8.21 |        11.37 | 56.85 |
| CUDA C++ |      22.77 |        7.04 |         9.28 | 39.09 |

#### Accuracy vs NumPy (FP32, rtol = atol = 0.001)

| Backend  | Worst max abs error | Worst relative L2 error | Result |
|----------|--------------------:|------------------------:|:------:|
| CuPy     |            8.00e-03 |                2.89e-06 |  PASS  |
| CUDA C++ |            1.10e-02 |                3.76e-06 |  PASS  |

### Serial vs streaming (CUDA C++)

200-frame ensembles; 50 ms acquisition time at a 4 kHz PRF.

#### Serial (ms)

| Stage     | Median |    p95 |    Min |
|-----------|-------:|-------:|-------:|
| Init      | 22.655 | 23.102 | 22.568 |
| Process   |  6.772 |  6.793 |  6.749 |
| Filter    |  8.770 |  8.829 |  8.735 |
| **Total** | 38.197 | 38.709 | 38.069 |

#### Streaming, 3 slots, window = hop = 200 (ms)

| Metric  | Median |    p95 |    Min |
|---------|-------:|-------:|-------:|
| Period  | 32.115 | 32.866 | 31.741 |
| Latency | 96.424 | 97.762 | 95.743 |

#### Summary

| Mode      | Time per ensemble (median) | Throughput (Mpixels/s) | Real-time factor |
|-----------|---------------------------:|-----------------------:|-----------------:|
| Serial    |                   38.20 ms |                 1014.3 |            1.31× |
| Streaming |                   32.12 ms |                 1206.4 |            1.56× |

*Note:* The real-time factor is acquisition time divided by processing time; values above 1× mean processing keeps up with acquisition. Here, the clutter filter runs 1.31× (serial) and 1.56× (streaming) faster than the 50 ms needed to acquire each 200-frame ensemble.

## Validation

Since I didn't have immediate access to UFUS data, I decided to generate synthetic data with PyMUST, the Python version of the MUST toolbox. I modeled blood vessels as moving point scatterers surrounded by (mostly) static tissue, and simulated sequences of 20 and 200 frames. This gives the clutter filter motion it can separate from the stationary background. (Some of the metrics above are from the filtering of simulated data). I used the results from a temporal mean subtraction filter (this is a VERY basic filter and not really used in production, but it's an wasy way to test the functionality of my filter) and wall filter using the same tested dataset and compared the results to my sSVD filter.

![Comparison between different clutter filters](imgs/clutter_filter_comparison_2x2.png)

*<p align="center">Clutter filtering a noisy phantom using different filters, simulated using PyMUST</p>*


### Metrics

I tested the sSVD clutter filter on simulated data consisting of 4 blood vessels with flow velocities ranging from 10 to 150 mm/s.

Signed contrast-to-noise ratio (CNR) and vessel-to-background power ratio
(VBR) were calculated using ground-truth vessel geometry and identical
background masks on linear power Doppler data:

$$
\mathrm{CNR}_{\mathrm{signed}} =
\frac{\mu_s-\mu_b}{\sqrt{\sigma_s^2+\sigma_b^2}}
$$

$$
\mathrm{VBR}_{\mathrm{dB}} =
10\log_{10}\left(\frac{\mu_s}{\mu_b}\right)
$$

#### Overall Performance

| Method | Mean Signed CNR | Mean VBR (dB) |
|---|---:|---:|
| Butterworth (250 Hz) | 0.217 | 1.838 |
| sSVD | ***0.355*** | ***2.811*** |

#### Per-Vessel Performance

| Vessel | Peak Velocity (mm/s) | Wall Filter (250 Hz) CNR* | sSVD CNR* | Wall Filter VBR (dB) | sSVD VBR (dB) |
|---|---:|---:|---:|---:|---:|
| V1 | 150 | 1.436 | **1.481** | **10.664** | 10.314 |
| V2 | 25 | -0.070 | **0.355** | -0.439 | **2.959** |
| V3 | 10 | -0.263 | **-0.225** | -1.479 | **-1.018** |
| V4 | 15 | -0.234 | **-0.190** | -1.393 | **-1.012** |

*All CNR values in this table are signed.

#### Key Findings

- **63.6% improvement in mean signed CNR** compared to the
  250 Hz Butterworth wall filter.
- **0.94 dB improvement in mean VBR** over the best VBR among the
  three reported wall-filter configurations.
- **3.40 dB improvement in VBR for vessel 2**, demonstrating improved
  slow-flow contrast.
- Comparable contrast performance for the fast-flowing large artery.

These results show that the sSVD filter can more cleanly pick up on slow flowing blood vessels due to its spatiotemporal nature as opposed to the fixed frequency filtering of the wall filter. However, both methods struggled to resolve the two slowest vessels.

It's important to note that these results are specific to this dataset, so in real-time or in different dataset, the cutoffs will naturally differ.


## More on the system

The CUDA is the main filtering logic, but to make it usable within a system, especially for research purposes, it's better to have a Python or MATLAB API; fin my case, I decided to develop Python bindings.

### Software stack

| Component                  | Version / details                          |
|----------------------------|--------------------------------------------|
| GPU                        | NVIDIA RTX PRO 4000 Blackwell              |
| CUDA Toolkit (nvcc)        | 12.8 (V12.8.61)                            |
| GPU libraries              | CUDA Runtime, cuBLAS, cuSOLVER             |
| Host compiler              | g++ 12.5.0                                 |
| Python                     | 3.14.4                                     |
| Python bindings            | pybind11 3.1.0                             |
| Array computing            | NumPy 2.5.5, CuPy 14.2.0 (`cupy-cuda12x`)  |
| Simulation and beamforming | PyMUST 0.1.10                              |
| Visualization              | Matplotlib 3.11.2                          |
| Build                      | Make                                       |

## Repository structure

- `src`: contains the CUDA sources and harness files
- `ufus_data`: contains a file to generate some UFUS data -> by default, it generates 200 temporal frames 3 blood vessels.
- `benchmarks`: has all of the benchmarking files that I used (and will use) for development
- `imgs`: houses the generated images from the filtering scripts
- `filters`: contains the compared filters, specifically temporal mean subtraction and wall filters

### How did I use AI?

I primarily used AI to help me write and format the Python harnesses for the CUDA code, refactor and clean up the code for readability, generate some boilerplate code, write the LaTeX for the math, and generate tables and format my benchmarking and validation data. It basically filled in some of the cracks in development. I oversaw all of the experimental design, simulation setup, CUDA/numerical verification, and interpretation of results.

## Getting started

*Prerequisite*: you need access to a GPU (who would've thought) -> I used the GPU provided by my research lab

### How to run the code
- Clone the repository
- Create a virtual Python environment: `python -m venv .venv`
- Install the required libraries: `pip install requirements.txt`

### Building the Python Bindings
To `make` the APIs, run the following:
```bash
# Serial API
make SRC=src/harness/cudaPD_fp32.cu NAME=clutter_filter_fp32

# Streaming API
make SRC=src/cuda/pd2_stream.cu NAME=clutter_filter_stream
```

### Python API usage example
```python
import numpy as np
from clutter_filter_fp32 import ClutterFilterContext

TISSUE_MODES = 10
NOISE_MODES = 5

# IQ data: (depth, lateral, temporal frames)
iq = np.load("flow_frames.npz")["iq_bf"]

# building the Casorati matrix and reformatting into column-major for cuBLAS
S = np.asfortranarray(iq.reshape(-1, iq.shape[-1]), dtype=np.complex64) # reshapes (m, n, k) into (m*n, k)

ctx = ClutterFilterContext()

try:
    ctx.init(S)
    ctx.process()
    power_doppler = np.array(ctx.filter(tissue_modes=TISSUE_MODES, noise_modes=NOISE_MODES), copy=True)
    pd = power_doppler.reshape(iq.shape[:2]) # reshaoes into (m x n)

finally:
    ctx.destroy()
```

## Next steps

- ***Integrate this code onto an existing ultrasound system and test it on real data***
- *Build in **SSM thresholding** into the CUDA code to automate cutting off the tissue and noise modes*
- *Optimize streamed execution design* -> maybe add more streams for compute or find a way to copy data onto the GPU more efficiently