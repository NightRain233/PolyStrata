# terminal/tools/omni - Standalone native companion daemon for MiniCPM-o 5.5
# (Audio Whisper encoder + 20L Llama TTS semantic-to-S3 + O5 Token2Wav Conformer/DiT/HiFT).
#
# Zero external ML dependencies, zero ggml, zero Strata core modifications:
#   - Reuses ../vision/own/gguf_lite.{h,cpp} and ../vision/own/vit_f16.h read-only.
#   - On Apple platforms: Accelerate (-DACCELERATE_NEW_LAPACK) + Metal + MPSMatrixMultiplication.
#   - On non-Apple platforms: optional NVIDIA CUDA/cuBLAS backend (-DSTRATA_OMNI_CUDA=ON) or C++17 CPU fallback.
#
# Standalone build:
#   cmake -S terminal/tools/omni -B build-omni -DCMAKE_BUILD_TYPE=Release [-DSTRATA_OMNI_CUDA=ON] && cmake --build build-omni -j
#   build-omni/test_omni
#   build-omni/strata-omni --audio <audio.gguf> --tts <tts.gguf> --projector <proj.gguf> --t2w-dir <t2w-dir> --serve
cmake_minimum_required(VERSION 3.21)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_omni C CXX)
  set(STRATA_OMNI_STANDALONE ON)
endif()

option(STRATA_PORTABLE "build for other PCs: static MSVC runtime" ON)
if(STRATA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

option(STRATA_OMNI_CUDA "Build strata-omni with NVIDIA CUDA/cuBLAS backend" OFF)
if(STRATA_OMNI_CUDA)
  if(APPLE)
    message(FATAL_ERROR "strata_omni: STRATA_OMNI_CUDA is not supported on Apple platforms")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      set(CMAKE_CUDA_ARCHITECTURES native)
    else()
      message(FATAL_ERROR "strata_omni: set CMAKE_CUDA_ARCHITECTURES explicitly on CMake < 3.24")
    endif()
  endif()
endif()

set(STRATA_VISION_OWN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vision/own")
if(NOT EXISTS "${STRATA_VISION_OWN_DIR}/gguf_lite.cpp")
  message(FATAL_ERROR "strata_omni: cannot locate ${STRATA_VISION_OWN_DIR}/gguf_lite.cpp")
endif()

add_library(strata_omni_core STATIC
  audio_whisper.mm
  tts_llama.mm
  t2w_conformer.cpp
  t2w_dit.mm
  t2w_hift.cpp
  t2w_hift_metal.mm
  token2wav.cpp
  "${STRATA_VISION_OWN_DIR}/gguf_lite.cpp"
)

target_include_directories(strata_omni_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${STRATA_VISION_OWN_DIR}"
)
target_compile_features(strata_omni_core PUBLIC cxx_std_17)

find_package(Threads REQUIRED)
target_link_libraries(strata_omni_core PUBLIC Threads::Threads)

if(STRATA_OMNI_CUDA)
  add_library(strata_omni_cuda OBJECT
    audio_whisper_cuda.cu
    tts_llama_cuda.cu
    t2w_conformer_cuda.cu
    t2w_dit_cuda.cu
    t2w_hift_cuda.cu
  )
  target_include_directories(strata_omni_cuda PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${STRATA_VISION_OWN_DIR}"
  )
  target_compile_definitions(strata_omni_cuda PRIVATE STRATA_OMNI_CUDA=1)
  target_compile_options(strata_omni_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  )
  target_link_libraries(strata_omni_cuda PRIVATE CUDA::cublas CUDA::cudart)
  set_target_properties(strata_omni_cuda PROPERTIES
    CUDA_STANDARD 17
    CUDA_SEPARABLE_COMPILATION OFF
  )
  target_sources(strata_omni_core PRIVATE $<TARGET_OBJECTS:strata_omni_cuda>)
  target_compile_definitions(strata_omni_core PUBLIC STRATA_OMNI_CUDA=1)
  target_link_libraries(strata_omni_core PUBLIC CUDA::cublas CUDA::cudart)
endif()

if(APPLE)
  set_source_files_properties(audio_whisper.mm tts_llama.mm t2w_dit.mm t2w_hift_metal.mm PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-xobjective-c++;-fobjc-arc;-O3"
  )
  set_source_files_properties(t2w_conformer.cpp t2w_hift.cpp token2wav.cpp PROPERTIES
    COMPILE_OPTIONS "-O3"
  )
  target_compile_definitions(strata_omni_core PUBLIC
    STRATA_OMNI_APPLE=1
    ACCELERATE_NEW_LAPACK=1
  )
  target_link_libraries(strata_omni_core PUBLIC
    "-framework Accelerate"
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework Foundation"
  )
elseif(MSVC)
  set_source_files_properties(audio_whisper.mm tts_llama.mm t2w_dit.mm t2w_hift_metal.mm PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "/TP;/O2"
  )
else()
  set_source_files_properties(audio_whisper.mm tts_llama.mm t2w_dit.mm t2w_hift_metal.mm PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-O3"
  )
  set_source_files_properties(t2w_conformer.cpp t2w_hift.cpp token2wav.cpp PROPERTIES
    COMPILE_OPTIONS "-O3"
  )
endif()

add_executable(strata-omni omni_main.cpp)
target_link_libraries(strata-omni PRIVATE strata_omni_core)
set(_strata_utf8_manifest "${CMAKE_CURRENT_SOURCE_DIR}/../vision/strata-utf8.manifest")
if(MSVC AND EXISTS "${_strata_utf8_manifest}")
  target_sources(strata-omni PRIVATE "${_strata_utf8_manifest}")
endif()
if(UNIX AND NOT APPLE)
  # Relocatable package layout: resolve bundled runtime libraries beside strata-omni via $ORIGIN.
  set_target_properties(strata-omni PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN")
  target_link_options(strata-omni PRIVATE -Wl,--enable-new-dtags)
endif()

add_executable(test_omni test_omni.cpp)
target_link_libraries(test_omni PRIVATE strata_omni_core)

if(NOT STRATA_OMNI_STANDALONE)
  set_target_properties(strata-omni test_omni PROPERTIES EXCLUDE_FROM_ALL ON)
endif()

enable_testing()
add_test(NAME test_omni COMMAND test_omni)
