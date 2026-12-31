#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>

#include <cublas_v2.h> // for Hermitian Transpose and GEMM
#include <cusolverDn.h> // for eigendecomposition of Hermitian matrix
#include <cuda_runtime.h>

#include "cublas_utils.h"

using data_type = cuDoubleComplex;

// kernel to calculate sum of vector of a matrix -> used in final PD calculation
__global__ void PD_sum(data_type* D, double* PD, int m, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i >= m) return;
    double sum = 0.0;
    for(int j = 0; j < k; j++) {
        data_type val = D[j*m+i];
        sum += (val.x*val.x) + (val.y*val.y);
    }

    PD[i] = sum;
}

int main(int argc, char **argv) {
    cublasHandle_t cublasH = NULL;
    cusolverDnHandle_t solverH = NULL;

    cudaStream_t stream = NULL;

    const int m = 28;
    const int n = 32;
    const int lda = m;
    const int ldc = n;

    const int tissue_modes = 6;
    const int noise_modes = 4;

    const int k = n - noise_modes - tissue_modes;

    std::vector<data_type> A(m * n);
    std::vector<data_type> C(n * n);
    std::vector<data_type> D(m * k);
    std::vector<double> PD(m);

    // Fixed seed for reproducibility
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-5.0, 5.0);

    // Generate complex matrix in column-major order
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) {
            A[j * lda + i] = make_cuDoubleComplex(dist(gen), dist(gen));
        }
    }
    const double alpha = 1.0;
    const double beta = 0.0;

    data_type *d_A = nullptr;
    data_type *d_C = nullptr;
    data_type *d_D = nullptr;
    double *d_PD = nullptr;

    cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;
    cublasOperation_t transa = CUBLAS_OP_C;

    cusolverEigMode_t jobz = CUSOLVER_EIG_MODE_VECTOR; // specifies cusolver to solve for eigenvectors
    double* d_W = nullptr; // array of Hermitian matrix eigenvalues
    data_type* d_work = nullptr;
    int* d_info = nullptr;
    int lwork = 0;
    int info = 0;

    std::vector<double> W(n);

    const data_type alpha_zgemm = make_cuDoubleComplex(1.0, 0.0);
    const data_type beta_zgemm  = make_cuDoubleComplex(0.0, 0.0);

    // printf("A\n");
    // print_matrix(m, n, A.data(), lda);
    // printf("=====\n");

    // create context handles for cublas and cusolver
    CUBLAS_CHECK(cublasCreate(&cublasH));
    CUSOLVER_CHECK(cusolverDnCreate(&solverH));

    // initialize system-wide stream
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // create corresponding streams
    CUBLAS_CHECK(cublasSetStream(cublasH, stream));
    CUSOLVER_CHECK(cusolverDnSetStream(solverH, stream));

    // copy data to device
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A), sizeof(data_type) * A.size()));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_C), sizeof(data_type) * C.size()));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_D), m * k * sizeof(data_type)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_PD), m * sizeof(double)));

    CUDA_CHECK(cudaMemcpyAsync(d_A, A.data(), sizeof(data_type) * A.size(), cudaMemcpyHostToDevice, stream));

    // compute Hermitian covariance matrix -> MM1
    CUBLAS_CHECK(cublasZherk(
        cublasH, 
        uplo, transa, 
        n, m, 
        &alpha, 
        d_A, lda, 
        &beta,
        d_C, ldc
    ));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_W), n*sizeof(double)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_info), sizeof(int)));

    // checks how much memory is needed
    CUSOLVER_CHECK(cusolverDnZheevd_bufferSize(
        solverH, 
        jobz, uplo,
        n, d_C, ldc, 
        d_W, &lwork
    ));

    printf("Workspace elements: %d\n", lwork);
    printf("Workspace bytes: %zu\n", lwork * sizeof(data_type));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_work), lwork*sizeof(data_type)));

    // solves for eigenvectors and eigenvalues -> E
    CUSOLVER_CHECK(cusolverDnZheevd(
        solverH,
        jobz, uplo,
        n, d_C, ldc,
        d_W, d_work, lwork,
        d_info
    ));
    CUDA_CHECK(cudaMemcpyAsync(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (info != 0) {
        fprintf(stderr, "Eigendecomposition failed: info = %d\n", info);
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaFree(d_D));
        CUDA_CHECK(cudaFree(d_PD));
        CUDA_CHECK(cudaFree(d_W));
        CUDA_CHECK(cudaFree(d_work));
        CUDA_CHECK(cudaFree(d_info));
        CUBLAS_CHECK(cublasDestroy(cublasH));
        CUSOLVER_CHECK(cusolverDnDestroy(solverH));
        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaDeviceReset());
        return EXIT_FAILURE;
    }

    data_type* d_Vbeta = d_C + noise_modes * ldc;

    // reconstructs matrix after discarding tissue and noise modes -> MM2
    CUBLAS_CHECK(cublasZgemm(
        cublasH,
        CUBLAS_OP_N, CUBLAS_OP_N,
        m, k, n, 
        &alpha_zgemm,
        d_A, lda, d_Vbeta, ldc,
        &beta_zgemm,
        d_D, m
    ));

    const int threads = 256;
    const int blocks = (m + threads - 1) / threads;
    PD_sum<<<blocks, threads, 0, stream>>>(d_D, d_PD, m, k);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(C.data(), d_C, sizeof(data_type) * C.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(D.data(), d_D, sizeof(data_type) * D.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(PD.data(), d_PD, sizeof(double) * PD.size(), cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (info == 0) {
        printf("Eigendecomposition successful\n");
    }
    else if (info < 0) {
        printf("Invalid argument: %d\n", -info);
    }
    else {
        printf("Eigendecomposition failed to converge\n");
    }

    printf("D\n");
    print_matrix(m, k, D.data(), m);
    printf("=====\n");
    printf("PD\n");
    print_matrix(m, 1, PD.data(), m);

    /* free resources */
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_D));
    CUDA_CHECK(cudaFree(d_PD));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_info));

    // destroy context handles
    CUBLAS_CHECK(cublasDestroy(cublasH));
    CUSOLVER_CHECK(cusolverDnDestroy(solverH));

    CUDA_CHECK(cudaStreamDestroy(stream));

    CUDA_CHECK(cudaDeviceReset());

    return EXIT_SUCCESS;
}