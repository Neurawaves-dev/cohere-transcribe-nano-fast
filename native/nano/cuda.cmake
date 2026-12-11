option(NANO_CUDA "Build the experimental GTX 1650 Ti CUDA linear backend" OFF)
option(NANO_CUDA_FP32 "Use FP32 cuBLAS GEMM instead of FP16 GemmEx for multi-row linears" ON)

if(NANO_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES 75-real)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_sources(nano PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda.cu")
  target_compile_definitions(nano PRIVATE NANO_CUDA=1)
  if(NANO_CUDA_FP32)
    target_compile_definitions(nano PRIVATE NANO_CUDA_FP32GEMM=1)
  endif()
  set_target_properties(nano PROPERTIES
    CUDA_ARCHITECTURES 75-real
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
  )
  target_link_libraries(nano PRIVATE CUDA::cudart CUDA::cublas)
  if(TARGET CUDA::cublasLt)
    target_link_libraries(nano PRIVATE CUDA::cublasLt)
  endif()
  if(TARGET CUDA::cufft)
    target_link_libraries(nano PRIVATE CUDA::cufft)
  endif()
endif()
