# CUDA SVD Clutter Filter for Real-Time Power Doppler Imaging 

A GPU-accelerated clutter filter for Power Doppler imaging that takes in IQ-beamformed ultrasound data with an arbitrary number of temporal frames.

## Benchmarks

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