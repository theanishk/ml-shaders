#include "MetalApp.h"
#include <iostream>
#include <cstring> // memcpy
#include <algorithm>

MetalApp::MetalApp() {
    createDeviceAndQueue();
}

MetalApp::~MetalApp() {
    releaseAllPipelines();

    if (m_library) { m_library->release(); m_library = nullptr; }
    if (m_queue) { m_queue->release(); m_queue = nullptr; }
    if (m_device) { m_device->release(); m_device = nullptr; }
}

void MetalApp::createDeviceAndQueue() {
    m_device = MTL::CreateSystemDefaultDevice();
    if (!m_device) {
        std::cerr << "No Metal device found.\n";
        return;
    }
    std::cout << "Using GPU device: " << m_device->name()->utf8String() << std::endl;

    m_queue = m_device->newCommandQueue();
    if (!m_queue) {
        std::cerr << "Failed to create command queue.\n";
        return;
    }

    NS::Error* error = nullptr;
    m_library = m_device->newDefaultLibrary();
    if (!m_library) {
        std::cerr << "Failed to load default.metallib. Is it next to the executable?\n";
    }
}

MTL::ComputePipelineState* MetalApp::getPipeline(const std::string& kernelName) {
    auto it = m_psoCache.find(kernelName);
    if (it != m_psoCache.end()) return it->second;

    if (!m_library || !m_device) return nullptr;

    NS::Error* error = nullptr;
    NS::String* nsName = NS::String::string(kernelName.c_str(), NS::UTF8StringEncoding);
    MTL::Function* fn = m_library->newFunction(nsName);
    nsName->release();

    if (!fn) {
        std::cerr << "Kernel '" << kernelName << "' not found in metallib.\n";
        return nullptr;
    }

    MTL::ComputePipelineState* pso = m_device->newComputePipelineState(fn, &error);
    fn->release();

    if (!pso || error) {
        std::cerr << "Failed to create pipeline for '" << kernelName << "': "
                  << (error ? error->localizedDescription()->utf8String() : "(unknown)") << "\n";
        return nullptr;
    }

    m_psoCache[kernelName] = pso;
    return pso;
}

void MetalApp::releaseAllPipelines() {
    for (auto &kv : m_psoCache) {
        if (kv.second) kv.second->release();
    }
    m_psoCache.clear();
}

// Helper: compute dispatch sizes robustly
static void computeDispatchSizes(MTL::ComputePipelineState* pso, uint32_t N,
                                 MTL::Size &gridSize, MTL::Size &threadsPerGroup) {
    NS::UInteger width = pso->threadExecutionWidth();
    NS::UInteger maxPerGroup = pso->maxTotalThreadsPerThreadgroup();
    NS::UInteger tgSize = std::min<NS::UInteger>(width, maxPerGroup);
    if (tgSize == 0) tgSize = 1;
    threadsPerGroup = MTL::Size::Make(tgSize, 1, 1);
    gridSize = MTL::Size::Make(static_cast<NS::UInteger>(N), 1, 1);
}

// Run add_vectors kernel: expects kernel signature:
// kernel void add_vectors(device const float* A [[buffer(0)]],
//                         device const float* B [[buffer(1)]],
//                         device float* C [[buffer(2)]],
//                         uint id [[thread_position_in_grid]])
bool MetalApp::runAddVectors(const std::vector<float>& A,
                             const std::vector<float>& B,
                             std::vector<float>& C,
                             uint32_t N)
{
    if (!m_device || !m_queue) return false;
    if (A.size() < N || B.size() < N) return false;
    C.assign(N, 0.0f);

    MTL::ComputePipelineState* pso = getPipeline("add_vectors");
    if (!pso) return false;

    // Create buffers (Shared for simplicity; use Private+Blit for best performance on discrete GPUs)
    auto opts = MTL::ResourceStorageModeShared;
    MTL::Buffer* bufA = m_device->newBuffer(A.data(), N * sizeof(float), opts);
    MTL::Buffer* bufB = m_device->newBuffer(B.data(), N * sizeof(float), opts);
    MTL::Buffer* bufC = m_device->newBuffer(N * sizeof(float), opts);
    if (!bufA || !bufB || !bufC) {
        std::cerr << "Buffer allocation failed.\n";
        if (bufA) bufA->release();
        if (bufB) bufB->release();
        if (bufC) bufC->release();
        return false;
    }

    // Command buffer & encoder
    MTL::CommandBuffer* cmd = m_queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
    enc->setComputePipelineState(pso);
    enc->setBuffer(bufA, 0, 0);
    enc->setBuffer(bufB, 0, 1);
    enc->setBuffer(bufC, 0, 2);

    MTL::Size gridSize, threadsPerGroup;
    computeDispatchSizes(pso, N, gridSize, threadsPerGroup);
    enc->dispatchThreads(gridSize, threadsPerGroup);
    enc->endEncoding();

    cmd->commit();
    cmd->waitUntilCompleted();

    // Copy results back
    float* cPtr = static_cast<float*>(bufC->contents());
    std::memcpy(C.data(), cPtr, N * sizeof(float));

    // cleanup
    bufA->release();
    bufB->release();
    bufC->release();
    enc->release();
    cmd->release();

    return true;
}

// Run scale_vectors kernel: expects signature using constant float& scale in buffer(1)
bool MetalApp::runScaleVector(const std::vector<float>& in,
                              float scale,
                              std::vector<float>& out,
                              uint32_t N)
{
    if (!m_device || !m_queue) return false;
    if (in.size() < N) return false;
    out.assign(N, 0.0f);

    MTL::ComputePipelineState* pso = getPipeline("scale_vectors");
    if (!pso) return false;

    auto opts = MTL::ResourceStorageModeShared;
    MTL::Buffer* bufIn = m_device->newBuffer(in.data(), N * sizeof(float), opts);
    MTL::Buffer* bufOut = m_device->newBuffer(N * sizeof(float), opts);
    MTL::Buffer* bufScale = m_device->newBuffer(&scale, sizeof(float), opts);
    if (!bufIn || !bufOut || !bufScale) {
        std::cerr << "Buffer allocation failed.\n";
        if (bufIn) bufIn->release();
        if (bufOut) bufOut->release();
        if (bufScale) bufScale->release();
        return false;
    }

    MTL::CommandBuffer* cmd = m_queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
    enc->setComputePipelineState(pso);
    enc->setBuffer(bufIn, 0, 0);
    enc->setBuffer(bufScale, 0, 1); // constant float& scale
    enc->setBuffer(bufOut, 0, 2);

    MTL::Size gridSize, threadsPerGroup;
    computeDispatchSizes(pso, N, gridSize, threadsPerGroup);
    enc->dispatchThreads(gridSize, threadsPerGroup);
    enc->endEncoding();

    cmd->commit();
    cmd->waitUntilCompleted();

    float* outPtr = static_cast<float*>(bufOut->contents());
    std::memcpy(out.data(), outPtr, N * sizeof(float));

    bufIn->release();
    bufOut->release();
    bufScale->release();
    enc->release();
    cmd->release();

    return true;
}
