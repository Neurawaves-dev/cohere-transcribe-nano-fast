cmake_minimum_required(VERSION 3.20)
project(crispasr_abi_smoke LANGUAGES CXX)

set(CRISPASR_ROOT
    "${CMAKE_CURRENT_LIST_DIR}/../../third_party/crispasr-0.8.57-vulkan/lib"
    CACHE PATH "Extracted CrispASR native library bundle")

find_library(CRISPASR_LIBRARY
    NAMES crispasr
    PATHS "${CRISPASR_ROOT}/lib"
    NO_DEFAULT_PATH
    REQUIRED)

add_executable(crispasr_abi_smoke main.cpp)
target_compile_features(crispasr_abi_smoke PRIVATE cxx_std_17)
target_include_directories(crispasr_abi_smoke PRIVATE
    "${CRISPASR_ROOT}/include"
    "${CRISPASR_ROOT}/ggml/include")
target_link_libraries(crispasr_abi_smoke PRIVATE "${CRISPASR_LIBRARY}")
set_target_properties(crispasr_abi_smoke PROPERTIES
    BUILD_RPATH "${CRISPASR_ROOT}/lib"
    INSTALL_RPATH "${CRISPASR_ROOT}/lib")

add_executable(crispasr_abi_transcribe transcribe.cpp)
target_compile_features(crispasr_abi_transcribe PRIVATE cxx_std_17)
target_include_directories(crispasr_abi_transcribe PRIVATE
    "${CRISPASR_ROOT}/include"
    "${CRISPASR_ROOT}/ggml/include")
target_link_libraries(crispasr_abi_transcribe PRIVATE "${CRISPASR_LIBRARY}")
set_target_properties(crispasr_abi_transcribe PROPERTIES
    BUILD_RPATH "${CRISPASR_ROOT}/lib"
    INSTALL_RPATH "${CRISPASR_ROOT}/lib")
