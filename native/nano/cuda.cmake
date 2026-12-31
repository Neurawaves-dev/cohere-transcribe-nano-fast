option(NANO_CUDA "Build the native NVIDIA CUDA backend (compute capability 7.5 or newer)" OFF)
option(NANO_CUDA_FP32 "Use FP32 cuBLAS GEMM instead of FP16 GemmEx for multi-row linears" ON)

option(NANO_CUDA_Q8_TENSOR_EXPERIMENT "Build unqualified T4 INT8 Tensor Core Q8 comparator" OFF)

option(NANO_CUDA_SM75_EXPERIMENT "Build packed SM75-optimized kernels (runtime eligibility checked separately)" ON)

if(NANO_CUDA)
  if(NANO_CUDA_Q8_TENSOR_EXPERIMENT)
    target_compile_definitions(nano PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:NANO_CUDA_Q8_TENSOR_EXPERIMENT=1>")
  endif()
  if(NANO_CUDA_SM75_EXPERIMENT)
    target_compile_definitions(nano PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:NANO_CUDA_SM75_EXPERIMENT=1>")
  endif()
  # A compact default ships both the SM75 cubin and compute_75 PTX.
  # Keep the caller's cache entry or CUDAARCHS initializer; numeric targets
  # with no suffix request both native binary and PTX under CMake.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures for Nano")
  endif()
  enable_language(CUDA)
  # Stock packed kernels require SM75 or newer. Let CMake/NVCC validate
  # other architecture syntax and availability (including native/all).
  foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(arch MATCHES "^([0-9]+)(-real|-virtual)?$" AND CMAKE_MATCH_1 LESS 75)
      message(FATAL_ERROR "Nano CUDA requires compute capability 7.5 or newer; unsupported target: ${arch}")
    endif()
  endforeach()
  message(STATUS "Nano CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
  find_package(CUDAToolkit REQUIRED)
  target_sources(nano PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda.cu")
  target_compile_definitions(nano PRIVATE NANO_CUDA=1)
  if(NANO_CUDA_FP32)
    target_compile_definitions(nano PRIVATE NANO_CUDA_FP32GEMM=1)
  endif()
  set_target_properties(nano PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
  )
  foreach(library cublasLt cufft)
    if(NOT TARGET CUDA::${library})
      message(FATAL_ERROR "Nano CUDA requires toolkit target CUDA::${library}")
    endif()
  endforeach()
  target_link_libraries(nano PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cufft)
endif()
