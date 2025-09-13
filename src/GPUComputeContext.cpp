#include "GPUComputeContext.hpp"
#include <iostream>

// GPUComputeContext
GPUComputeContext::GPUComputeContext() {
    // Initialize Metal device
    mtlDevice = MTL::CreateSystemDefaultDevice();
    if (!mtlDevice) {
        std::cerr << "Failed to create Metal device. \n";
    }

    // Create command queue
    mtlCommandQueue = mtlDevice->newCommandQueue();
    if (!mtlCommandQueue) {
        mtlDevice->release();
        std::cerr << "Failed to create Metal command queue. \n";
    }
}

GPUComputeContext::~GPUComputeContext() {
    // Clear all kernels
    mtlKernels.clear();
    // Release Metal resources
    if (mtlLibrary) {
        mtlLibrary->release();
        mtlLibrary = nullptr;   // Avoid dangling pointer
    }

    if (mtlCommandQueue) {
        mtlCommandQueue->release();
        mtlCommandQueue = nullptr;
    }

    if (mtlDevice) {
        mtlDevice->release();
        mtlDevice = nullptr;
    }
}

bool GPUComputeContext::initializeLibrary(const char* metalLibPath) {
    NS::Error* error = nullptr;

    if (metalLibPath) {
        // Load library from file
        NS::String* path = NS::String::string(metalLibPath, NS::UTF8StringEncoding);
        mtlLibrary = mtlDevice->newLibrary(path, &error);
        path->release();
    } else {
        // Load default library
        mtlLibrary = mtlDevice->newDefaultLibrary();
    }

    if (!mtlLibrary) {
        if (error) {
            std::cerr << "Failed to create Metal library: " + std::string(error->localizedDescription()->utf8String()) << std::endl;
        } else {
            std::cerr << "Failed to create Metal library: Unknown error" << std::endl;
        }
        return false;
    }
    return true;
}

GPUComputeKernel* GPUComputeContext::createKernel(const std::string& kernelName) {
    
    // Find kernel
    auto it = mtlKernels.find(kernelName);
    if (it != mtlKernels.end()) {
        return it->second.get();
    }

    // Create new kernel (if not already stored in m_kernels)
    NS::String* nsKernelName = NS::String::string(kernelName.c_str(), NS::UTF8StringEncoding);
    MTL::Function* mtlFunction = mtlLibrary->newFunction(nsKernelName);
    nsKernelName->release();

    if (!mtlFunction) {
        std::cerr << "Failed to create Metal function: " << kernelName << std::endl;
        return nullptr;
    }

    std::unique_ptr<GPUComputeKernel> newKernel = std::make_unique<GPUComputeKernel>(mtlDevice, mtlFunction);
    mtlFunction->release();

    if (!newKernel->pipelineState()) {
        std::cerr << "Failed to create Metal pipeline state for kernel: " << kernelName << std::endl;
        return nullptr;
    }
    
    GPUComputeKernel* kernelPtr = newKernel.get();
    mtlKernels[kernelName] = std::move(newKernel);
    return kernelPtr;
}

GPUComputeBuffer* GPUComputeContext::createBuffer(size_t size, MTL::ResourceOptions options) {
    return new GPUComputeBuffer(mtlDevice, size, options);
}

GPUComputeBuffer* GPUComputeContext::createBuffer(const void* data, size_t size, MTL::ResourceOptions options) {
    return new GPUComputeBuffer(mtlDevice, data, size, options);
}

GPUComputeChain* GPUComputeContext::beginCommandChain() {
    return new GPUComputeChain(this);
}

// GPUComputeBuffer
GPUComputeBuffer::GPUComputeBuffer(MTL::Device* device, size_t size, MTL::ResourceOptions options) {
    mtlSize = size;
    mtlBuffer = device->newBuffer(size, options);
    if (!mtlBuffer) {
        std::cerr << "Failed to create buffer of size " << size << std::endl;
    }
}

GPUComputeBuffer::GPUComputeBuffer(MTL::Device* device, const void* data, size_t size, MTL::ResourceOptions options) {
    mtlSize = size;
    mtlBuffer = device->newBuffer(data, size, options);
    if (!mtlBuffer) {
        std::cerr << "Failed to create and initialize buffer of size " << size << std::endl;
    }
}

GPUComputeBuffer::~GPUComputeBuffer() {
    if (mtlBuffer) {
        mtlBuffer->release();
        mtlBuffer = nullptr;
    }
}

void GPUComputeBuffer::readData(void* dst, size_t size, size_t offset) const {
    if (!mtlBuffer) {
        std::cerr << "Invalid buffer." << std::endl;
        return;
    }

    if (offset + size > mtlSize) {
        std::cerr << "Read exceeds buffer size." << std::endl;
        return;
    }

    size_t bytesToCopy = std::min(size, mtlSize - offset);

    void* src = static_cast<char*>(mtlBuffer->contents()) + offset;
    std::memcpy(dst, src, bytesToCopy);
}

void GPUComputeBuffer::writeData(const void* src, size_t size, size_t offset) {
    if (!mtlBuffer) {
        std::cerr << "Invalid buffer." << std::endl;
        return;
    }

    if (offset + size > mtlSize) {
        std::cerr << "Write exceeds buffer size." << std::endl;
        return;
    }

    size_t bytesToCopy = std::min(size, mtlSize - offset);

    void* dst = static_cast<char*>(mtlBuffer->contents()) + offset;
    std::memcpy(dst, src, bytesToCopy);
}

// Kernel implementation
GPUComputeKernel::GPUComputeKernel(MTL::Device* device, MTL::Function* function) {
    mtlDevice = device;
    mtlFunction = function;

    if (mtlFunction) {
        _kernelName = mtlFunction->name()->utf8String();

        NS::Error* error = nullptr;
        mtlPipelineState = mtlDevice->newComputePipelineState(mtlFunction, &error);
        if (!mtlPipelineState) {
            std::cerr << "Failed to create Metal pipeline state for kernel: " << _kernelName << 
            ". " << error->localizedDescription()->utf8String() << std::endl;
        }
    }
}

GPUComputeKernel::~GPUComputeKernel() {
    if (mtlPipelineState) {
        mtlPipelineState->release();
        mtlPipelineState = nullptr;
    }
}

MTL::Size GPUComputeKernel::suggestedThreadgroupSize(MTL::Size gridSize) const {
    if (!mtlPipelineState) return { 0, 0, 0 };

    // Get threadgroup size limits from the pipeline
    NS::UInteger threadExecutionWidth = mtlPipelineState->threadExecutionWidth();
    NS::UInteger maxThreadsPerThreadgroup = mtlPipelineState->maxTotalThreadsPerThreadgroup();

    // Calculate recommended threadgroup size based on grid size and pipeline limits
    MTL::Size threadgroupSize;
    threadgroupSize.width = threadExecutionWidth;
    threadgroupSize.height = 1;
    threadgroupSize.depth = 1;

    // For 2D grids (square threadgroups, 32 is an optimal size for height)
    if (gridSize.height > 1) {
        threadgroupSize.height = std::min(maxThreadsPerThreadgroup / threadgroupSize.width, static_cast<NS::UInteger>(32));
    }

    // Safety check (We don't go above max limit)
    if (threadgroupSize.width * threadgroupSize.height > maxThreadsPerThreadgroup) {
        threadgroupSize.width = maxThreadsPerThreadgroup / threadgroupSize.height;
    }

    return threadgroupSize;
}

GPUComputeChain::GPUComputeChain(GPUComputeContext* context) {
    mtlContext = context;
    
    if (mtlContext && mtlContext->commandQueue()) {
        mtlCommandBuffer = mtlContext->commandQueue()->commandBuffer();
    }
}

GPUComputeChain::~GPUComputeChain() {
    if (mtlCommandBuffer) {
        mtlCommandBuffer->release();
        mtlCommandBuffer = nullptr;
    }
}

GPUComputeChain* GPUComputeChain::addKernel(
    GPUComputeKernel* kernel,
    MTL::Size gridSize,
    const std::vector<GPUComputeBuffer*>& buffers,
    const std::vector<size_t>& offsets
) {
    // Return current chain if invalid
    if (!kernel || !mtlContext || !mtlCommandBuffer) {
        return this;
    }

    // Create a new dispatch entry
    KernelDispatch dispatch;
    dispatch.kernel = kernel;
    dispatch.gridSize = gridSize;
    dispatch.buffers = buffers;
    
    // If offsets are not provided, use zeroes
    if (dispatch.offsets.empty()) {
        dispatch.offsets.resize(dispatch.buffers.size(), 0);
    } else {
        dispatch.offsets = offsets;
    }

    mtlKernelDispatches.push_back(dispatch);
    return this;
}

void GPUComputeChain::dispatch(bool waitUntilCompleted) {
    if (!mtlCommandBuffer || mtlKernelDispatches.empty()) {
        return;
    }

    // Encode all queued kernels
    for (const auto& dispatch : mtlKernelDispatches) {
        // Create a compute command encoder
        MTL::ComputeCommandEncoder* encoder = mtlCommandBuffer->computeCommandEncoder();
        if (!encoder) {
            std::cerr << "Failed to create compute command encoder." << std::endl;
            continue;
        }

        encoder->setComputePipelineState(dispatch.kernel->pipelineState());

        // Bind buffers ('buffers' is a vector)
        for (size_t i = 0; i < dispatch.buffers.size(); ++i) {
            if (dispatch.buffers[i] && dispatch.buffers[i]->buffer()) {
                encoder->setBuffer(dispatch.buffers[i]->buffer(), dispatch.offsets[i], i);
            } else {
                std::cerr << "Invalid buffer at index " << i << " for kernel " << dispatch.kernel->kernelName() << std::endl;
            }
        }

        // Calculate optimal threadgroupsize
        MTL::Size threadgroupSize = dispatch.kernel->suggestedThreadgroupSize(dispatch.gridSize);

        // Dispatch threads
        encoder->dispatchThreads(dispatch.gridSize, threadgroupSize);
        encoder->endEncoding();
        encoder->release();
    }

    // Commit the command buffer
    mtlCommandBuffer->commit();

    if (waitUntilCompleted) {
        mtlCommandBuffer->waitUntilCompleted();
    }
}