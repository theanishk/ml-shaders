cmake_minimum_required(VERSION 3.15)
project(MetalApp)

set(CMAKE_CXX_STANDARD 17)

# -- Include Metal Framework --
include_directories(${CMAKE_SOURCE_DIR}/metal-cpp)

# -- Add source files --
add_executable(MetalApp src/main.cpp src/GPUComputeKernel.cpp)

# -- Compile Metal Shaders to metallib --
set(METAL_LIB default.metallib)
add_custom_command(
    OUTPUT ${METAL_LIB}
    COMMAND xcrun -sdk macosx metal -c ${CMAKE_SOURCE_DIR}/shaders/MyShaders.metal -o MyShaders.air
    COMMAND xcrun -sdk macosx metallib MyShaders.air -o ${METAL_LIB}
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/MyShaders.metal
)

add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/default.metallib
    COMMAND xcrun -sdk macosx metal -c ${CMAKE_SOURCE_DIR}/shaders/linearAlgebra.metal -o ${CMAKE_BINARY_DIR}/linearAlgebra.air
    COMMAND xcrun -sdk macosx metal -c ${CMAKE_SOURCE_DIR}/shaders/machineLearning.metal -o ${CMAKE_BINARY_DIR}/machineLearning.air
    COMMAND xcrun -sdk macosx metallib ${CMAKE_BINARY_DIR}/linearAlgebra.air ${CMAKE_BINARY_DIR}/machineLearning.air -o ${CMAKE_BINARY_DIR}/default.metallib
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/linearAlgebra.metal ${CMAKE_SOURCE_DIR}/shaders/machineLearning.metal
)

add_custom_target(MetalShaders ALL DEPENDS ${METAL_LIB})
add_dependencies(MetalApp MetalShaders)

# 
target_include_directories(MetalApp PRIVATE ${CMAKE_SOURCE_DIR}/src)
