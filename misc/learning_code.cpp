#include <iostream>
#include <vector>
#include <cstring> // for std::memcpy if you want it

// metal-cpp requires these before including the headers
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

int main(int, char**) {
    // ObjC autorelease pool (metal-cpp uses refcounted objects)
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();

    // 1) Device + Queue
    MTL::Device* pDevice = MTL::CreateSystemDefaultDevice();
    if (pDevice) {
        std::cout << "Using GPU device: " << pDevice->name()->utf8String() << std::endl;
    } else {
        std::cerr << "No Metal device found.\n"; return 1;
    }

    MTL::CommandQueue* pQueue = pDevice->newCommandQueue();
    if (!pQueue) { std::cerr << "Failed to create command queue.\n"; return 1; }

    // 2) Load the default metallib and get the kernel functions
    NS::Error* error = nullptr;
    MTL::Library* library = pDevice->newDefaultLibrary();
    if (!library) {
        std::cerr << "newDefaultLibrary() returned null. "
                  << "Is default.metallib next to the executable?\n";
        return 1;
    }

    // 3) Include kernels and Create pipeline state object (PSO)
    // Add vectors kernel
    MTL::Function* addFn = library->newFunction(NS::String::string("add_vectors", NS::UTF8StringEncoding));
    if (!addFn) {
        std::cerr << "Kernel 'add_vectors' not found in default.metallib.\n";
        return 1;
    }
    
    MTL::ComputePipelineState* psoAdd = pDevice->newComputePipelineState(addFn, &error);
    if (!psoAdd || error) {
        std::cerr << "Failed to create compute pipeline: "
        << (error ? error->localizedDescription()->utf8String() : "(unknown)") << "\n";
        return 1;
    }
    

    // 4) Host data
    const uint32_t N = 2e8; // total elements
    std::vector<float> A(N, 1.0f), B(N, 2.0f), C(N, 0.0f);

    // 5) Buffers
    auto opts = MTL::ResourceStorageModeShared; // Shared storage b/w CPU and GPU
    MTL::Buffer* bufA       = pDevice->newBuffer(A.data(), N*sizeof(float), opts);
    MTL::Buffer* bufB       = pDevice->newBuffer(B.data(), N*sizeof(float), opts);
    MTL::Buffer* bufC       = pDevice->newBuffer(N*sizeof(float), opts);
    if (!bufA || !bufB || !bufC) {
        std::cerr << "Failed to allocate one or more buffers.\n"; return 1;
    }

    // 5) Encode compute pass to command buffer
    // for vector addition
    MTL::CommandBuffer* pCmd = pQueue->commandBuffer();
    MTL::ComputeCommandEncoder* pEnc = pCmd->computeCommandEncoder();

    pEnc->setComputePipelineState(psoAdd);
    pEnc->setBuffer(bufA, 0, 0); // buffer(0)
    pEnc->setBuffer(bufB, 0, 1); // buffer(1)
    pEnc->setBuffer(bufC, 0, 2); // buffer(2)


    // Choose threadgroup size using the pipeline's natural width
    NS::UInteger w = psoAdd->threadExecutionWidth(); // e.g., 32/64
    MTL::Size threadsPerGroup = MTL::Size::Make(w, 1, 1);
    MTL::Size gridSize        = MTL::Size::Make(N, 1, 1);

    pEnc->dispatchThreads(gridSize, threadsPerGroup);
    pEnc->endEncoding();

    // 6) Submit and wait
    pCmd->commit();
    pCmd->waitUntilCompleted();

    // 7) Read results (Shared storage: buffer is directly CPU-visible)
    // We can copy out, or just read via pointer:
    float* cPtr = static_cast<float*>(bufC->contents());
    std::memcpy(C.data(), cPtr, N*sizeof(float));

    // 8) Quick sanity print
    std::cout << "C[0..4]: ";
    for (int i = 0; i < 5; ++i) std::cout << C[i] << (i+1<5 ? ", " : "\n");

    // 9) Cleanup
    bufA->release();
    bufB->release();
    bufC->release();
    pEnc->release();
    psoAdd->release();
    addFn->release();
    library->release();
    pCmd->release();
    pQueue->release();
    pDevice->release();
    pool->release();
    return 0;
}
