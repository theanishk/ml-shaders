# ml-shaders

ml-shaders provides optimized GPU shaders for linear algebra and machine learning tasks using Apple's Metal framework.

## Features

- Metal shader code for linear algebra operations
- Machine learning GPU kernels
- C++ integration for Metal compute workflows

## Directory Structure

- `shaders/` - Metal shader source files (`.metal`)
- `src/` - C++ source files for GPU compute context and kernel management
- `metal-cpp/` - Metal C++ API headers
- `misc/` - Additional utilities and learning code

## Building

This project uses CMake for building. To build the project:

```sh
mkdir build
cd build
cmake ..
make
```

This will compile the Metal shaders and the C++ executable.

## Usage
After building, you can run the executable to execute GPU-accelerated linear algebra and machine learning operations.

## Requirements
- macOS with Xcode command line tools
- CMake 3.15 or higher
- Metal-capable GPU

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.