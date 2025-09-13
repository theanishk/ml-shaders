#include "GPUComputeContext.hpp"
#include <vector>
#include <iostream>

int main() {
    auto context = std::make_unique<GPUComputeContext>();
    if (!context->initialize("build/default.metallib")) {
        std::cerr << "Failed to initialize Metal context" << std::endl;
        return 1;
    }

    // Example: Linear Regression Training
    const uint numSamples = 1000;
    const uint numFeatures = 5;
    
    // Prepare training data
    std::vector<float> features(numSamples * numFeatures, 1.0f);  // X
    std::vector<float> targets(numSamples, 2.0f);                // y
    std::vector<float> weights(numFeatures, 0.1f);               // w
    float bias = 0.0f;                                           // b
    
    // Create uniforms
    MLUniforms mlUniforms = {
        .numSamples = numSamples,
        .numFeatures = numFeatures,
        .numClasses = 1,
        .batchSize = numSamples,
        .learningRate = 0.01f,
        .epochs = 100
    };
    
    // Create GPU buffers
    auto bufFeatures = std::unique_ptr<GPUComputeBuffer>(
        context->createBuffer(features.data(), features.size() * sizeof(float)));
    auto bufTargets = std::unique_ptr<GPUComputeBuffer>(
        context->createBuffer(targets.data(), targets.size() * sizeof(float)));
    auto bufWeights = std::unique_ptr<GPUComputeBuffer>(
        context->createBuffer(weights.data(), weights.size() * sizeof(float)));
    auto bufBias = std::unique_ptr<GPUComputeBuffer>(
        context->createBuffer(&bias, sizeof(float)));
    auto bufPredictions = std::unique_ptr<GPUComputeBuffer>(
        context->createBuffer(numSamples * sizeof(float)));
    auto bufUniforms = std::unique_ptr<GPUComputeBuffer>(
        context->createBuffer(&mlUniforms, sizeof(MLUniforms)));
    
    // Get kernels
    auto forwardKernel = context->getKernel("linearRegressionForward");
    auto lossKernel = context->getKernel("computeMSELoss");
    
    // Training loop
    for (uint epoch = 0; epoch < mlUniforms.epochs; ++epoch) {
        auto chain = std::unique_ptr<GPUComputeChain>(context->beginComputeChain());
        
        // Forward pass
        chain->addKernel(forwardKernel, MTL::Size(numSamples, 1, 1),
                        {bufFeatures.get(), bufWeights.get(), bufBias.get(), 
                         bufPredictions.get(), bufUniforms.get()});
        
        chain->dispatch(true);
        
        if (epoch % 10 == 0) {
            // Read predictions for monitoring
            std::vector<float> predictions(numSamples);
            bufPredictions->readData(predictions.data(), predictions.size() * sizeof(float));
            std::cout << "Epoch " << epoch << ", First prediction: " << predictions[0] << std::endl;
        }
    }
    
    return 0;
}