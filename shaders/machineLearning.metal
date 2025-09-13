#include <metal_stdlib>
using namespace metal;

// Uniforms for ML algorithms
struct MLUniforms {
    uint numSamples;     // Number of training examples
    uint numFeatures;    // Number of features
    uint numClasses;     // Number of classes (for classification)
    uint batchSize;      // Mini-batch size
    float learningRate;  // Learning rate for gradient descent
    uint epochs;         // Number of training epochs
};

/*
  Linear Regression - Forward Pass: predictions = X * weights + bias
  Grid size: (numSamples, 1, 1)
*/
kernel void linearRegressionForward(
    device const float* features [[ buffer(0) ]],    // X: (numSamples x numFeatures)
    device const float* weights [[ buffer(1) ]],     // w: (numFeatures x 1)
    device const float& bias [[ buffer(2) ]],        // b: scalar
    device float* predictions [[ buffer(3) ]],       // y_pred: (numSamples x 1)
    constant MLUniforms& uniforms [[ buffer(4) ]],
    uint sampleId [[ thread_position_in_grid ]]
) {
    if (sampleId >= uniforms.numSamples) return;
    
    float prediction = bias;
    for (uint f = 0; f < uniforms.numFeatures; ++f) {
        prediction += features[sampleId * uniforms.numFeatures + f] * weights[f];
    }
    predictions[sampleId] = prediction;
}

/*
  Mean Squared Error Loss Computation
  Grid size: (numSamples, 1, 1)
*/
kernel void computeMSELoss(
    device const float* predictions [[ buffer(0) ]],
    device const float* targets [[ buffer(1) ]],
    device float* loss [[ buffer(2) ]],
    constant MLUniforms& uniforms [[ buffer(3) ]],
    uint id [[ thread_position_in_grid ]],
    uint tid [[ thread_index_in_threadgroup ]],
    uint threadgroup_size [[ threads_per_threadgroup ]]
) {
    threadgroup float partialLoss[256];
    
    float localLoss = 0.0f;
    for (uint i = id; i < uniforms.numSamples; i += threadgroup_size) {
        float diff = predictions[i] - targets[i];
        localLoss += diff * diff;
    }
    
    partialLoss[tid] = localLoss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // Parallel reduction
    for (uint stride = threadgroup_size/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partialLoss[tid] += partialLoss[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    if (tid == 0) {
        atomic_fetch_add_explicit((device atomic_float*)loss, 
                                  partialLoss[0] / (2.0f * uniforms.numSamples), 
                                  memory_order_relaxed);
    }
}

/*
  Gradient Computation for Linear Regression
  Computes: dW = (1/m) * X^T * (predictions - targets)
  Grid size: (numFeatures, 1, 1)
*/
kernel void computeLinearRegressionGradients(
    device const float* features [[ buffer(0) ]],     // X: (numSamples x numFeatures)
    device const float* predictions [[ buffer(1) ]],  // y_pred: (numSamples x 1)
    device const float* targets [[ buffer(2) ]],      // y_true: (numSamples x 1)
    device float* weightGradients [[ buffer(3) ]],    // dW: (numFeatures x 1)
    device float* biasGradient [[ buffer(4) ]],       // db: scalar
    constant MLUniforms& uniforms [[ buffer(5) ]],
    uint featureId [[ thread_position_in_grid ]]
) {
    if (featureId >= uniforms.numFeatures) return;
    
    float gradient = 0.0f;
    float biasGrad = 0.0f;
    
    for (uint s = 0; s < uniforms.numSamples; ++s) {
        float error = predictions[s] - targets[s];
        gradient += features[s * uniforms.numFeatures + featureId] * error;
        
        // Only compute bias gradient for the first thread
        if (featureId == 0) {
            biasGrad += error;
        }
    }
    
    weightGradients[featureId] = gradient / uniforms.numSamples;
    
    if (featureId == 0) {
        *biasGradient = biasGrad / uniforms.numSamples;
    }
}

/*
  Update Parameters using Gradient Descent
  weights = weights - learningRate * gradients
  Grid size: (numFeatures, 1, 1)
*/
kernel void updateWeights(
    device float* weights [[ buffer(0) ]],
    device const float* gradients [[ buffer(1) ]],
    constant MLUniforms& uniforms [[ buffer(2) ]],
    uint featureId [[ thread_position_in_grid ]]
) {
    if (featureId >= uniforms.numFeatures) return;
    
    weights[featureId] -= uniforms.learningRate * gradients[featureId];
}

/*
  Sigmoid Activation Function: output = 1 / (1 + exp(-x))
  Grid size: (numElements, 1, 1)
*/
kernel void sigmoidActivation(
    device const float* input [[ buffer(0) ]],
    device float* output [[ buffer(1) ]],
    constant uint& numElements [[ buffer(2) ]],
    uint id [[ thread_position_in_grid ]]
) {
    if (id >= numElements) return;
    
    output[id] = 1.0f / (1.0f + exp(-input[id]));
}

/*
  ReLU Activation Function: output = max(0, x)
  Grid size: (numElements, 1, 1)
*/
kernel void reluActivation(
    device const float* input [[ buffer(0) ]],
    device float* output [[ buffer(1) ]],
    constant uint& numElements [[ buffer(2) ]],
    uint id [[ thread_position_in_grid ]]
) {
    if (id >= numElements) return;
    
    output[id] = max(0.0f, input[id]);
}

/*
  Softmax Activation Function (for classification)
  Grid size: (numSamples, 1, 1)
*/
kernel void softmaxActivation(
    device const float* input [[ buffer(0) ]],      // (numSamples x numClasses)
    device float* output [[ buffer(1) ]],           // (numSamples x numClasses)
    constant MLUniforms& uniforms [[ buffer(2) ]],
    uint sampleId [[ thread_position_in_grid ]]
) {
    if (sampleId >= uniforms.numSamples) return;
    
    // Find max for numerical stability
    float maxVal = -INFINITY;
    for (uint c = 0; c < uniforms.numClasses; ++c) {
        maxVal = max(maxVal, input[sampleId * uniforms.numClasses + c]);
    }
    
    // Compute exp and sum
    float sum = 0.0f;
    for (uint c = 0; c < uniforms.numClasses; ++c) {
        float expVal = exp(input[sampleId * uniforms.numClasses + c] - maxVal);
        output[sampleId * uniforms.numClasses + c] = expVal;
        sum += expVal;
    }
    
    // Normalize
    for (uint c = 0; c < uniforms.numClasses; ++c) {
        output[sampleId * uniforms.numClasses + c] /= sum;
    }
}

/*
  Cross-Entropy Loss for Classification
  Grid size: (numSamples, 1, 1)
*/
kernel void crossEntropyLoss(
    device const float* predictions [[ buffer(0) ]],  // (numSamples x numClasses)
    device const float* targets [[ buffer(1) ]],      // (numSamples x numClasses) - one-hot
    device float* loss [[ buffer(2) ]],               // scalar
    constant MLUniforms& uniforms [[ buffer(3) ]],
    uint id [[ thread_position_in_grid ]],
    uint tid [[ thread_index_in_threadgroup ]],
    uint threadgroup_size [[ threads_per_threadgroup ]]
) {
    threadgroup float partialLoss[256];
    
    float localLoss = 0.0f;
    for (uint i = id; i < uniforms.numSamples; i += threadgroup_size) {
        for (uint c = 0; c < uniforms.numClasses; ++c) {
            uint idx = i * uniforms.numClasses + c;
            localLoss -= targets[idx] * log(max(predictions[idx], 1e-15f));
        }
    }
    
    partialLoss[tid] = localLoss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // Parallel reduction
    for (uint stride = threadgroup_size/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partialLoss[tid] += partialLoss[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    if (tid == 0) {
        atomic_fetch_add_explicit((device atomic_float*)loss, 
                                  partialLoss[0] / uniforms.numSamples, 
                                  memory_order_relaxed);
    }
}

/*
  Batch Normalization
  output = (input - mean) / sqrt(variance + epsilon) * gamma + beta
  Grid size: (numFeatures, 1, 1)
*/
kernel void batchNormalization(
    device const float* input [[ buffer(0) ]],       // (batchSize x numFeatures)
    device const float* mean [[ buffer(1) ]],        // (numFeatures)
    device const float* variance [[ buffer(2) ]],    // (numFeatures)
    device const float* gamma [[ buffer(3) ]],       // (numFeatures)
    device const float* beta [[ buffer(4) ]],        // (numFeatures)
    device float* output [[ buffer(5) ]],            // (batchSize x numFeatures)
    constant MLUniforms& uniforms [[ buffer(6) ]],
    uint featureId [[ thread_position_in_grid ]]
) {
    if (featureId >= uniforms.numFeatures) return;
    
    float epsilon = 1e-5f;
    float norm_factor = 1.0f / sqrt(variance[featureId] + epsilon);
    
    for (uint b = 0; b < uniforms.batchSize; ++b) {
        uint idx = b * uniforms.numFeatures + featureId;
        float normalized = (input[idx] - mean[featureId]) * norm_factor;
        output[idx] = normalized * gamma[featureId] + beta[featureId];
    }
}