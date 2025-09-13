#pragma once

#include <Metal/Metal.hpp>
#include <Foundation/Foundation.hpp>
#include <vector>
#include <string>
#include <unordered_map>

class MetalApp {
public:
    MetalApp();
    ~MetalApp();

    // Run elementwise addition: C = A + B
    // A, B, C must have size N.
    bool runAddVectors(const std::vector<float>& A,
                       const std::vector<float>& B,
                       std::vector<float>& C,
                       uint32_t N);

    // Run scale: out = scale * in
    bool runScaleVector(const std::vector<float>& in,
                        float scale,
                        std::vector<float>& out,
                        uint32_t N);

private:
    // helpers
    MTL::ComputePipelineState* getPipeline(const std::string& kernelName);
    void createDeviceAndQueue();
    void releaseAllPipelines();

    // Metal objects
    MTL::Device*            m_device{nullptr};
    MTL::CommandQueue*      m_queue{nullptr};
    MTL::Library*           m_library{nullptr};

    // Cache compiled PSOs (one per kernel name)
    std::unordered_map<std::string, MTL::ComputePipelineState*> m_psoCache;
};
