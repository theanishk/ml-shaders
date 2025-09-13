#pragma once

#include <Metal/Metal.hpp>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

// Uniform structures matching the Metal shaders
struct LinearAlgebraUniforms {
    unsigned int rows;
    unsigned int cols;
    unsigned int vectorLength;
    unsigned int matrixARows;
    unsigned int matrixACols;
    unsigned int matrixBRows;
    unsigned int matrixBCols;
};

struct MLUniforms {
    unsigned int numSamples;
    unsigned int numFeatures;
    unsigned int numClasses;
    unsigned int batchSize;
    float learningRate;
    unsigned int epochs;
};

class GPUComputeBuffer;
class GPUComputeKernel;
class GPUComputeChain;

class GPUComputeContext {
public:
    GPUComputeContext();
    ~GPUComputeContext();

    // Initialize a library (nullptr for default library)
    bool initializeLibrary(const char* metalLibPath = "");

    // Create a kernel by name
    GPUComputeKernel* createKernel(const std::string& kernelName);

    // Create an empty buffer
    GPUComputeBuffer* createBuffer(size_t size, MTL::ResourceOptions options = MTL::ResourceStorageModeShared);

    // Create a buffer and initialize with data
    GPUComputeBuffer* createBuffer(const void* data, size_t size, MTL::ResourceOptions options = MTL::ResourceStorageModeShared);

    // Begin a command chain to sequence executions
    GPUComputeChain* beginCommandChain();

    // Get underlying Metal objects
    MTL::Device* device() const { return mtlDevice; };
    MTL::CommandQueue* commandQueue() const { return mtlCommandQueue; };
    MTL::Library* library() const { return mtlLibrary; };

private:
    MTL::Device* mtlDevice{nullptr};
    MTL::CommandQueue* mtlCommandQueue{nullptr};
    MTL::Library* mtlLibrary{nullptr};
    std::unordered_map<std::string, std::unique_ptr<GPUComputeKernel>> mtlKernels;
};

// Class to manage Metal buffers
class GPUComputeBuffer {
public:
    GPUComputeBuffer(MTL::Device* device, size_t size, MTL::ResourceOptions options);
    GPUComputeBuffer(MTL::Device* device, const void* data, size_t size, MTL::ResourceOptions options);
    ~GPUComputeBuffer();

    // Read data from the buffer to host memory (GPU VRAM -> CPU RAM)
    void readData(void* dst, size_t size, size_t offset = 0) const;

    // Write data to the buffer from host memory (CPU RAM -> GPU VRAM)
    void writeData(const void* src, size_t size, size_t offset = 0);

    // Get the underlying Metal buffer
    MTL::Buffer* buffer() const { return mtlBuffer; };

    // Get the size of the buffer
    size_t size() const { return mtlSize; }

private:
    MTL::Buffer* mtlBuffer{nullptr};
    size_t mtlSize{0};
};

// Class to manage Metal compute kernels
class GPUComputeKernel {
public:
    GPUComputeKernel(MTL::Device* device, MTL::Function* function);
    ~GPUComputeKernel();

    // Get kernel properties
    MTL::Device* device() const { return mtlDevice; }
    MTL::ComputePipelineState* pipelineState() const { return mtlPipelineState; }
    const std::string& kernelName() const { return _kernelName; }

    // Calculate optimal thread dimensions
    MTL::Size suggestedThreadgroupSize(MTL::Size gridSize) const;

private:
    MTL::Device* mtlDevice{nullptr};
    MTL::Function* mtlFunction{nullptr};
    MTL::ComputePipelineState* mtlPipelineState{nullptr};
    std::string _kernelName;
};

// Class to manage Metal command chains
class GPUComputeChain {
public:
    GPUComputeChain(GPUComputeContext* context);
    ~GPUComputeChain();

    // Add kernel execution to chain
    GPUComputeChain* addKernel(
        GPUComputeKernel* kernel,
        MTL::Size gridSize,
        const std::vector<GPUComputeBuffer*>& buffers,
        const std::vector<size_t>& offsets = {}
    );

    // Encode and dispatch all kernels in sequence
    void dispatch(bool waitUntilCompleted = true);

private:
    GPUComputeContext* mtlContext;
    MTL::CommandBuffer* mtlCommandBuffer{nullptr};

    struct KernelDispatch {
        GPUComputeKernel* kernel;
        MTL::Size gridSize;
        std::vector<GPUComputeBuffer*> buffers;
        std::vector<size_t> offsets;
    };

    std::vector<KernelDispatch> mtlKernelDispatches;
};