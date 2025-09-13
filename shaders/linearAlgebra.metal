#include <metal_stdlib>
using namespace metal;

// Uniforms struct for passing matrix/vector dimensions
struct LinearAlgebraUniforms {
    uint rows;
    uint cols;
    uint vectorLength;
    uint matrixARows;
    uint matrixACols;
    uint matrixBRows;
    uint matrixBCols;
};

/*
  Element-wise vector addition: C = A + B
*/
kernel void addVectors(
    device const float* vectorA [[ buffer(0) ]],
    device const float* vectorB [[ buffer(1) ]],
    device float* vectorC [[ buffer(2) ]],
    constant LinearAlgebraUniforms& uniforms [[ buffer(3) ]],
    uint id [[ thread_position_in_grid ]]
) {
    if (id < uniforms.vectorLength) {
        vectorC[id] = vectorA[id] + vectorB[id];
    }
}

/*
  Element-wise vector subtraction: C = A - B
*/
kernel void subtractVectors(
    device const float* vectorA [[ buffer(0) ]],
    device const float* vectorB [[ buffer(1) ]],
    device float* vectorC [[ buffer(2) ]],
    constant LinearAlgebraUniforms& uniforms [[ buffer(3) ]],
    uint id [[ thread_position_in_grid ]]
) {
    if (id < uniforms.vectorLength) {
        vectorC[id] = vectorA[id] - vectorB[id];
    }
}

/*
  Element-wise vector scaling: result = A * scale
*/
kernel void scaleVector(
    device const float* vectorA [[ buffer(0) ]],
    constant float& scale [[ buffer(1) ]],
    device float* result [[ buffer(2) ]],
    constant LinearAlgebraUniforms& uniforms [[ buffer(3) ]],
    uint id [[ thread_position_in_grid ]]
) {
    if (id < uniforms.vectorLength) {
        result[id] = vectorA[id] * scale;
    }
}

/*
  Dot Product: result = A • B (using parallel reduction)
*/
kernel void dotProduct(
    device const float* vectorA [[ buffer(0) ]],
    device const float* vectorB [[ buffer(1) ]],
    device float* result [[ buffer(2) ]],
    constant LinearAlgebraUniforms& uniforms [[ buffer(3) ]],
    uint id [[ thread_position_in_grid ]],
    uint tid [[ thread_index_in_threadgroup ]],
    uint threadgroup_size [[ threads_per_threadgroup ]]
) {
    threadgroup float partialSums[256];
    
    float sum = 0.0f;
    for (uint i = id; i < uniforms.vectorLength; i += threadgroup_size) {
        sum += vectorA[i] * vectorB[i];
    }
    
    partialSums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // Parallel reduction
    for (uint stride = threadgroup_size/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partialSums[tid] += partialSums[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    if (tid == 0) {
        atomic_fetch_add_explicit((device atomic_float*)result, partialSums[0], memory_order_relaxed);
    }
}

/*
  Matrix-Vector Multiplication: y = A * x
  Grid size: (rows, 1, 1)
*/
kernel void matrixVectorMultiply(
    device const float* matrix [[ buffer(0) ]],
    device const float* vector [[ buffer(1) ]],
    device float* result [[ buffer(2) ]],
    constant LinearAlgebraUniforms& uniforms [[ buffer(3) ]],
    uint row [[ thread_position_in_grid ]]
) {
    if (row >= uniforms.rows) return;
    
    float sum = 0.0f;
    for (uint col = 0; col < uniforms.cols; ++col) {
        sum += matrix[row * uniforms.cols + col] * vector[col];
    }
    result[row] = sum;
}

/*
  Matrix-Matrix Multiplication: C = A * B
  Grid size: (colsB, rowsA, 1)
*/
kernel void matrixMultiply(
    device const float* matrixA [[ buffer(0) ]],
    device const float* matrixB [[ buffer(1) ]],
    device float* matrixC [[ buffer(2) ]],
    constant LinearAlgebraUniforms& uniforms [[ buffer(3) ]],
    uint2 gid [[ thread_position_in_grid ]]
) {
    uint row = gid.y;
    uint col = gid.x;
    
    if (row >= uniforms.matrixARows || col >= uniforms.matrixBCols) return;
    
    float sum = 0.0f;
    for (uint k = 0; k < uniforms.matrixACols; ++k) {
        sum += matrixA[row * uniforms.matrixACols + k] * matrixB[k * uniforms.matrixBCols + col];
    }
    matrixC[row * uniforms.matrixBCols + col] = sum;
}

/*
  Matrix Transpose: B = A^T
  Grid size: (cols, rows, 1)
*/
kernel void matrixTranspose(
    device const float* input [[ buffer(0) ]],
    device float* output [[ buffer(1) ]],
    constant LinearAlgebraUniforms& uniforms [[ buffer(2) ]],
    uint2 gid [[ thread_position_in_grid ]]
) {
    uint col = gid.x;
    uint row = gid.y;
    
    if (row >= uniforms.rows || col >= uniforms.cols) return;
    
    uint inputIndex = row * uniforms.cols + col;
    uint outputIndex = col * uniforms.rows + row;
    
    output[outputIndex] = input[inputIndex];
}

/*
  Compute L2 Norm (Euclidean norm) of a vector
*/
kernel void vectorNorm(
    device const float* vector [[ buffer(0) ]],
    device float* result [[ buffer(1) ]],
    constant LinearAlgebraUniforms& uniforms [[ buffer(2) ]],
    uint id [[ thread_position_in_grid ]],
    uint tid [[ thread_index_in_threadgroup ]],
    uint threadgroup_size [[ threads_per_threadgroup ]]
) {
    threadgroup float partialSums[256];
    
    float sum = 0.0f;
    for (uint i = id; i < uniforms.vectorLength; i += threadgroup_size) {
        sum += vector[i] * vector[i];
    }
    
    partialSums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // Parallel reduction
    for (uint stride = threadgroup_size/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partialSums[tid] += partialSums[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    if (tid == 0) {
        atomic_fetch_add_explicit((device atomic_float*)result, sqrt(partialSums[0]), memory_order_relaxed);
    }
}

/*
  Element-wise matrix addition: C = A + B
*/
kernel void matrixAdd(
    device const float* matrixA [[ buffer(0) ]],
    device const float* matrixB [[ buffer(1) ]],
    device float* matrixC [[ buffer(2) ]],
    constant LinearAlgebraUniforms& uniforms [[ buffer(3) ]],
    uint id [[ thread_position_in_grid ]]
) {
    uint totalElements = uniforms.rows * uniforms.cols;
    if (id < totalElements) {
        matrixC[id] = matrixA[id] + matrixB[id];
    }
}