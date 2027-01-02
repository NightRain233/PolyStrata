# PolyStrata's own targets: strata-poly, the engine for the models read from their GGUF files (GLM 5.3 Flash,
# Qwen3.6, Gemma 4, LFM2.5, DeepSeek V4 Flash, Flint, Kolibri 1, ...), and its tests.  CMakeLists.txt calls
# strata_poly() after Strata's own targets exist; it uses their libraries (strata_kernels, strata_spec, the GPU
# runtime and BLAS targets).
#
# strata-poly needs no ggml and no llama.cpp: a prompt's quantized products are Strata's own kernels
# (src/poly/mmq_own.cu: int8 and fp16 tiles where the card has them, else a dequantized matrix and the BLAS library,
# which is the HIP and Turing path), the CPU experts' rows its quant layer (strata_quant), a prompt's attention on
# NVIDIA llama.cpp's flash-attention kernel cut down to its shapes (src/poly/fattn_mma_d256.cuh).  -DSTRATA_POLY_MMQ=ON
# builds the products llama.cpp's way instead (its MMQ kernels, its flash-attention kernel from its headers and the GDN
# adapter that needs them), from a llama.cpp checkout given as -DSTRATA_GGML_DIR: an override kept for two releases.

# Opt-in embedded debug info (/Z7) for MSVC Release builds so ccache/sccache can cache C++ objects
# instead of bypassing due to /Zi shared compile-time PDB writes (engine/CMakeLists.txt keeps /Zi by default).
# Final linked PDBs (/DEBUG /OPT:REF /OPT:ICF) remain unchanged.
function(_strata_poly_replace_msvc_zi_in_dir dir)
  get_directory_property(_dir_opts DIRECTORY "${dir}" COMPILE_OPTIONS)
  if(_dir_opts)
    list(TRANSFORM _dir_opts REPLACE "(^|:)/Zi(>|$)" "\\1/Z7\\2")
    set_property(DIRECTORY "${dir}" PROPERTY COMPILE_OPTIONS "${_dir_opts}")
  endif()
  get_directory_property(_dir_targets DIRECTORY "${dir}" BUILDSYSTEM_TARGETS)
  foreach(_t IN LISTS _dir_targets)
    get_target_property(_ttype "${_t}" TYPE)
    if(_ttype STREQUAL "INTERFACE_LIBRARY" OR _ttype STREQUAL "UTILITY" OR _ttype STREQUAL "GLOBAL_TARGET")
      continue()
    endif()
    get_target_property(_topts "${_t}" COMPILE_OPTIONS)
    if(_topts)
      list(TRANSFORM _topts REPLACE "(^|:)/Zi(>|$)" "\\1/Z7\\2")
      set_target_properties("${_t}" PROPERTIES COMPILE_OPTIONS "${_topts}")
    endif()
  endforeach()
  get_directory_property(_subdirs DIRECTORY "${dir}" SUBDIRECTORIES)
  foreach(_sub IN LISTS _subdirs)
    _strata_poly_replace_msvc_zi_in_dir("${_sub}")
  endforeach()
endfunction()

# Filter CMAKE_CUDA_ARCHITECTURES down to targets >= min_sm, optionally promoting 12x -> 12xa
# (e.g. 120-real -> 120a-real without double-appending 'a'). Expands "native" via
# CMAKE_CUDA_ARCHITECTURES_NATIVE when available, or keeps unknown/"native" tokens conservatively.
function(_strata_poly_filter_cuda_archs out_var min_sm promote_12xa)
  set(_scan)
  foreach(_raw IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_raw STREQUAL "native")
      if(DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE AND NOT "${CMAKE_CUDA_ARCHITECTURES_NATIVE}" STREQUAL "")
        list(APPEND _scan ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
      else()
        list(APPEND _scan "${_raw}")
      endif()
    else()
      list(APPEND _scan "${_raw}")
    endif()
  endforeach()
  set(_out)
  foreach(_tok IN LISTS _scan)
    if(_tok STREQUAL "all" OR _tok STREQUAL "all-major")
      if(min_sm EQUAL 120)
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
          list(APPEND _out 120a-real 121a-real)
        elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
          list(APPEND _out 120a-real)
        endif()
      else()
        list(APPEND _out "${_tok}")
      endif()
    elseif(_tok STREQUAL "native")
      list(APPEND _out "${_tok}")
    elseif(_tok MATCHES "^([0-9]+)([af]?)(-(real|virtual))?$")
      set(_num "${CMAKE_MATCH_1}")
      set(_arch_suffix "${CMAKE_MATCH_2}")
      set(_kind "${CMAKE_MATCH_3}")
      if(_num GREATER_EQUAL min_sm)
        if(promote_12xa AND _num MATCHES "^12[0-9]$" AND NOT _arch_suffix STREQUAL "a")
          list(APPEND _out "${_num}a${_kind}")
        else()
          list(APPEND _out "${_tok}")
        endif()
      endif()
    else()
      list(APPEND _out "${_tok}")
    endif()
  endforeach()
  if(_out)
    list(REMOVE_DUPLICATES _out)
  endif()
  set(${out_var} "${_out}" PARENT_SCOPE)
endfunction()

# Filter CMAKE_CUDA_ARCHITECTURES down to targets matching exact_sm (e.g. 89 for Ada-only
# kernels). Expands "native" via CMAKE_CUDA_ARCHITECTURES_NATIVE when available, and keeps
# "all", "all-major", or unexpanded "native" conservatively.
function(_strata_poly_filter_cuda_archs_exact out_var exact_sm)
  set(_scan)
  foreach(_raw IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_raw STREQUAL "native")
      if(DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE AND NOT "${CMAKE_CUDA_ARCHITECTURES_NATIVE}" STREQUAL "")
        list(APPEND _scan ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
      else()
        list(APPEND _scan "${_raw}")
      endif()
    else()
      list(APPEND _scan "${_raw}")
    endif()
  endforeach()
  set(_out)
  foreach(_tok IN LISTS _scan)
    if(_tok STREQUAL "all" OR _tok STREQUAL "all-major" OR _tok STREQUAL "native")
      list(APPEND _out "${_tok}")
    elseif(_tok MATCHES "^([0-9]+)([af]?)(-(real|virtual))?$")
      set(_num "${CMAKE_MATCH_1}")
      if(_num EQUAL exact_sm)
        list(APPEND _out "${_tok}")
      endif()
    else()
      list(APPEND _out "${_tok}")
    endif()
  endforeach()
  if(_out)
    list(REMOVE_DUPLICATES _out)
  endif()
  set(${out_var} "${_out}" PARENT_SCOPE)
endfunction()

# Emit a tiny C++ stub wrapper for a CUDA .cu file when no target SM architecture meets its floor.
# Preserves file mtime across incremental reconfigures when content is unchanged.
function(_strata_poly_write_stub_cpp out_var stem define_macro define_val include_file)
  set(_stub_path "${CMAKE_CURRENT_BINARY_DIR}/generated/poly/${stem}_stub.cpp")
  set(_stub_content "#define ${define_macro} ${define_val}\n#include \"${include_file}\"\n")
  set(_need_write ON)
  if(EXISTS "${_stub_path}")
    file(READ "${_stub_path}" _existing)
    if(_existing STREQUAL "${_stub_content}")
      set(_need_write OFF)
    endif()
  endif()
  if(_need_write)
    file(WRITE "${_stub_path}" "${_stub_content}")
  endif()
  set(${out_var} "${_stub_path}" PARENT_SCOPE)
endfunction()

macro(strata_poly)
option(STRATA_POLY_MSVC_Z7 "Use /Z7 embedded debug info instead of /Zi on MSVC Release builds for compiler-launcher caching" OFF)
option(STRATA_POLY_MINIMAL_UPSTREAM
       "Build strata-poly against a minimal upstream kernel library instead of full strata_kernels (opt-in)" OFF)
set(STRATA_POLY_NVCC_THREADS "0" CACHE STRING
    "nvcc --threads=N for strata-poly CUDA targets; 0 disables")
set(_strata_poly_hip_compress_default ON)
if(DEFINED ENV{STRATA_POLY_HIP_OFFLOAD_COMPRESS} AND "$ENV{STRATA_POLY_HIP_OFFLOAD_COMPRESS}" STREQUAL "0")
  set(_strata_poly_hip_compress_default OFF)
endif()
option(STRATA_POLY_HIP_OFFLOAD_COMPRESS
       "Compress HIP offload device code bundles with --offload-compress when supported"
       ${_strata_poly_hip_compress_default})
set(STRATA_POLY_HIP_PARALLEL_JOBS "0" CACHE STRING
    "clang++ -parallel-jobs=N for strata-poly HIP targets; 0 disables")
set(STRATA_POLY_GPU_JOB_POOL "0" CACHE STRING
    "Ninja compile job pool size for heavy strata-poly GPU targets; 0 disables")
foreach(_strata_poly_int_opt IN ITEMS STRATA_POLY_NVCC_THREADS STRATA_POLY_HIP_PARALLEL_JOBS STRATA_POLY_GPU_JOB_POOL)
  if(NOT "${${_strata_poly_int_opt}}" MATCHES "^[0-9]+$")
    message(FATAL_ERROR "${_strata_poly_int_opt} must be a non-negative integer (got '${${_strata_poly_int_opt}}')")
  endif()
endforeach()
if(STRATA_POLY_MSVC_Z7 AND MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  string(REGEX REPLACE "(^|[ \t])/Zi([ \t]|$)" "\\1/Z7\\2" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
  string(REGEX REPLACE "(^|[ \t])/Zi([ \t]|$)" "\\1/Z7\\2" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
  _strata_poly_replace_msvc_zi_in_dir("${CMAKE_CURRENT_SOURCE_DIR}")
  message(STATUS "strata-poly: MSVC Release debug info switched from /Zi to /Z7 (STRATA_POLY_MSVC_Z7=ON)")
endif()
if((STRATA_BUILD_TESTS OR STRATA_BUILD_POLY) AND NOT TARGET strata_poly_xgrammar)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar ${CMAKE_CURRENT_BINARY_DIR}/xgrammar EXCLUDE_FROM_ALL)
endif()
if(TARGET strata_quant AND (STRATA_BUILD_TESTS OR STRATA_BUILD_POLY))
  add_library(poly_cold_lut_cache STATIC src/poly/cold_lut_cache.cpp src/core/conversation_file.cpp)
  target_link_libraries(poly_cold_lut_cache PUBLIC strata_quant)

  # Opt-in EVEX AVX-512 VNNI multi-token NVFP4 CPU expert dot kernel (STRATA_POLY_CPU_NVFP4_AVX512=1, default OFF).
  if(STRATA_CPU_X86)
    include(CheckCXXCompilerFlag)
    if(MSVC)
      add_library(strata_poly_cpu_nvfp4_avx512 STATIC src/poly/cpu_nvfp4_avx512.cpp)
      target_include_directories(strata_poly_cpu_nvfp4_avx512 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_compile_definitions(strata_poly_cpu_nvfp4_avx512 PUBLIC STRATA_POLY_HAVE_CPU_NVFP4_AVX512=1)
      if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set_source_files_properties(src/poly/cpu_nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni")
      else()
        set_source_files_properties(src/poly/cpu_nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
      endif()
    else()
      check_cxx_compiler_flag(-mavx512f STRATA_POLY_HAS_MAVX512F)
      check_cxx_compiler_flag(-mavx512dq STRATA_POLY_HAS_MAVX512DQ)
      check_cxx_compiler_flag(-mavx512bw STRATA_POLY_HAS_MAVX512BW)
      check_cxx_compiler_flag(-mavx512vl STRATA_POLY_HAS_MAVX512VL)
      check_cxx_compiler_flag(-mavx512vnni STRATA_POLY_HAS_MAVX512VNNI)
      if(STRATA_POLY_HAS_MAVX512F AND STRATA_POLY_HAS_MAVX512DQ AND STRATA_POLY_HAS_MAVX512BW AND
         STRATA_POLY_HAS_MAVX512VL AND STRATA_POLY_HAS_MAVX512VNNI)
        add_library(strata_poly_cpu_nvfp4_avx512 STATIC src/poly/cpu_nvfp4_avx512.cpp)
        target_include_directories(strata_poly_cpu_nvfp4_avx512 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_definitions(strata_poly_cpu_nvfp4_avx512 PUBLIC STRATA_POLY_HAVE_CPU_NVFP4_AVX512=1)
        set_source_files_properties(src/poly/cpu_nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
          "-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx2;-mfma;-mf16c")
      else()
        add_library(strata_poly_cpu_nvfp4_avx512 INTERFACE)
      endif()
    endif()
  else()
    add_library(strata_poly_cpu_nvfp4_avx512 INTERFACE)
  endif()
endif()
if(STRATA_BUILD_TESTS)
  add_executable(glm_conversations_test src/poly/conversations_test.cpp src/poly/spill.cpp)
  if(MSVC)
    target_compile_options(glm_conversations_test PRIVATE /bigobj)
  endif()
  add_test(NAME glm_conversations_test COMMAND glm_conversations_test)
  add_executable(poly_spill_test src/poly/spill_test.cpp src/poly/spill.cpp)
  add_test(NAME poly_spill_test COMMAND poly_spill_test)
  add_executable(poly_guesses_test src/poly/guesses_test.cpp src/spec/draft_policy.cpp)
  target_include_directories(poly_guesses_test PRIVATE include)
  add_test(NAME poly_guesses_test COMMAND poly_guesses_test)
  add_executable(poly_solo_df2_leviathan_test src/poly/solo_df2_leviathan_test.cpp)
  target_include_directories(poly_solo_df2_leviathan_test PRIVATE src/poly)
  add_test(NAME poly_solo_df2_leviathan_test COMMAND poly_solo_df2_leviathan_test)
  add_executable(poly_tree_leviathan_test metal/poly_tests/poly_tree_leviathan_test.cpp src/poly/tree_leviathan.cpp)
  target_include_directories(poly_tree_leviathan_test PRIVATE src/poly)
  add_test(NAME poly_tree_leviathan_test COMMAND poly_tree_leviathan_test)
  add_executable(poly_tree_leviathan_simd_test src/poly/tree_leviathan_simd_test.cpp src/poly/tree_leviathan.cpp)
  target_include_directories(poly_tree_leviathan_simd_test PRIVATE src/poly)
  add_test(NAME poly_tree_leviathan_simd_test COMMAND poly_tree_leviathan_simd_test)
  add_executable(poly_solo_tree16_leviathan_test src/poly/solo_tree16_leviathan_test.cpp src/poly/solo_tree16_leviathan.cpp)
  target_include_directories(poly_solo_tree16_leviathan_test PRIVATE src/poly)
  target_compile_definitions(poly_solo_tree16_leviathan_test PRIVATE STRATA_POLY_SOLO_TREE16_STANDALONE=1)
  add_test(NAME poly_solo_tree16_leviathan_test COMMAND poly_solo_tree16_leviathan_test)
  add_executable(poly_wide_cap_test src/poly/wide_cap_test.cpp)
  add_test(NAME poly_wide_cap_test COMMAND poly_wide_cap_test)
  add_executable(poly_model_probe_test src/poly/model_probe_test.cpp)
  target_include_directories(poly_model_probe_test PRIVATE include src/poly)
  add_test(NAME poly_model_probe_test COMMAND poly_model_probe_test)
  add_executable(poly_auto_profile_test src/poly/auto_profile_test.cpp)
  target_include_directories(poly_auto_profile_test PRIVATE include src/poly)
  add_test(NAME poly_auto_profile_test COMMAND poly_auto_profile_test)
  add_executable(poly_cuda_step_r64_test src/poly/cuda_step_r64_test.cpp)
  target_include_directories(poly_cuda_step_r64_test PRIVATE include src/poly)
  add_test(NAME poly_cuda_step_r64_test COMMAND poly_cuda_step_r64_test)
  add_executable(poly_cuda_uma_test src/poly/cuda_uma_test.cpp)
  target_include_directories(poly_cuda_uma_test PRIVATE src/poly)
  add_test(NAME poly_cuda_uma_test COMMAND poly_cuda_uma_test)
  add_executable(poly_cuda_cpasync_ca_test src/poly/cuda_cpasync_ca_test.cpp)
  target_include_directories(poly_cuda_cpasync_ca_test PRIVATE src/poly)
  add_test(NAME poly_cuda_cpasync_ca_test COMMAND poly_cuda_cpasync_ca_test)
  add_executable(poly_cuda_qsa_prefill_plan_test src/poly/cuda_qsa_prefill_plan_test.cpp)
  target_include_directories(poly_cuda_qsa_prefill_plan_test PRIVATE src/poly)
  add_test(NAME poly_cuda_qsa_prefill_plan_test COMMAND poly_cuda_qsa_prefill_plan_test)
  add_executable(poly_cuda_h2d_probe_test src/poly/cuda_h2d_probe_test.cpp)
  target_include_directories(poly_cuda_h2d_probe_test PRIVATE src/poly)
  add_test(NAME poly_cuda_h2d_probe_test COMMAND poly_cuda_h2d_probe_test)
  add_executable(poly_kv_restore_clear_test src/poly/kv_restore_clear_test.cpp)
  add_test(NAME poly_kv_restore_clear_test COMMAND poly_kv_restore_clear_test)
  add_executable(kv_compact_refresh_test src/poly/kv_compact_refresh_test.cpp)
  target_include_directories(kv_compact_refresh_test PRIVATE src/poly)
  add_test(NAME kv_compact_refresh_test COMMAND kv_compact_refresh_test)
  add_executable(poly_vision_pictures_test src/poly/vision_pictures_test.cpp)
  target_include_directories(poly_vision_pictures_test PRIVATE include src/poly)
  add_test(NAME poly_vision_pictures_test COMMAND poly_vision_pictures_test)
  add_executable(poly_pos3d_map_test src/poly/pos3d_map_test.cpp)
  target_include_directories(poly_pos3d_map_test PRIVATE include src/poly)
  add_test(NAME poly_pos3d_map_test COMMAND poly_pos3d_map_test)
  add_executable(poly_duplex_session_test src/poly/duplex_session_test.cpp src/poly/duplex_session.cpp)
  target_include_directories(poly_duplex_session_test PRIVATE include src/poly)
  add_test(NAME poly_duplex_session_test COMMAND poly_duplex_session_test)
  add_executable(poly_bco_fold_last_test src/poly/bco_fold_last_test.cpp)
  target_include_directories(poly_bco_fold_last_test PRIVATE src/poly)
  add_test(NAME poly_bco_fold_last_test COMMAND poly_bco_fold_last_test)
  add_executable(poly_bco_cold_split_test src/poly/bco_cold_split_test.cpp)
  target_include_directories(poly_bco_cold_split_test PRIVATE src/poly)
  add_test(NAME poly_bco_cold_split_test COMMAND poly_bco_cold_split_test)
  add_executable(poly_bco_in_pass_mark_test src/poly/bco_in_pass_mark_test.cpp)
  target_include_directories(poly_bco_in_pass_mark_test PRIVATE src/poly)
  add_test(NAME poly_bco_in_pass_mark_test COMMAND poly_bco_in_pass_mark_test)
  add_executable(poly_prefill_drain_policy_test src/poly/prefill_drain_policy_test.cpp)
  target_include_directories(poly_prefill_drain_policy_test PRIVATE src/poly)
  add_test(NAME poly_prefill_drain_policy_test COMMAND poly_prefill_drain_policy_test)
  add_executable(poly_env_test src/poly/poly_env_test.cpp)
  target_include_directories(poly_env_test PRIVATE src/poly)
  add_test(NAME poly_env_test COMMAND poly_env_test)
  add_executable(poly_cold_lut_cache_test src/poly/cold_lut_cache_test.cpp)
  target_link_libraries(poly_cold_lut_cache_test PRIVATE poly_cold_lut_cache)
  add_test(NAME poly_cold_lut_cache_test COMMAND poly_cold_lut_cache_test)
  add_executable(poly_cold_budget_test src/poly/cold_budget_test.cpp)
  target_include_directories(poly_cold_budget_test PRIVATE include)
  add_test(NAME poly_cold_budget_test COMMAND poly_cold_budget_test)
  add_executable(poly_ple_warmer_test src/poly/ple_warmer_test.cpp)
  target_include_directories(poly_ple_warmer_test PRIVATE include src/poly)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_ple_warmer_test PRIVATE Threads::Threads)
  if(WIN32)
    target_link_libraries(poly_ple_warmer_test PRIVATE psapi)
  endif()
  add_test(NAME poly_ple_warmer_test COMMAND poly_ple_warmer_test)
  add_executable(poly_ple_global_prefetch_test src/poly/ple_global_prefetch_test.cpp)
  target_include_directories(poly_ple_global_prefetch_test PRIVATE include src/poly)
  add_test(NAME poly_ple_global_prefetch_test COMMAND poly_ple_global_prefetch_test)
  add_executable(poly_prefetch_expert_async_test src/poly/prefetch_expert_async_test.cpp src/poly/prefetch_expert_async.cpp)
  target_include_directories(poly_prefetch_expert_async_test PRIVATE include src/poly)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_prefetch_expert_async_test PRIVATE Threads::Threads)
  add_test(NAME poly_prefetch_expert_async_test COMMAND poly_prefetch_expert_async_test)
  add_executable(poly_ple_dequant_simd_test src/poly/ple_dequant_simd_test.cpp src/poly/ple_dequant_simd.cpp)
  target_include_directories(poly_ple_dequant_simd_test PRIVATE include src/poly)
  add_test(NAME poly_ple_dequant_simd_test COMMAND poly_ple_dequant_simd_test)
  add_executable(poly_lend_lite_test src/poly/spec/lend_lite_test.cpp src/poly/spec/lend_lite.cpp)
  target_include_directories(poly_lend_lite_test PRIVATE include src/poly)
  add_test(NAME poly_lend_lite_test COMMAND poly_lend_lite_test)
  add_executable(poly_vram_budget_test src/poly/vram_budget_test.cpp)
  target_include_directories(poly_vram_budget_test PRIVATE include)
  add_test(NAME poly_vram_budget_test COMMAND poly_vram_budget_test)
  add_executable(poly_wddm_hysteresis_test src/poly/wddm_hysteresis_test.cpp)
  target_include_directories(poly_wddm_hysteresis_test PRIVATE src/poly)
  add_test(NAME poly_wddm_hysteresis_test COMMAND poly_wddm_hysteresis_test)
  add_executable(poly_hip_hw_topo_test src/poly/hip_hw_topo_test.cpp)
  target_include_directories(poly_hip_hw_topo_test PRIVATE src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME poly_hip_hw_topo_test COMMAND poly_hip_hw_topo_test)
  add_executable(poly_vmm_big_pool_test src/poly/vmm_big_pool_test.cpp)
  target_include_directories(poly_vmm_big_pool_test PRIVATE src/poly)
  add_test(NAME poly_vmm_big_pool_test COMMAND poly_vmm_big_pool_test)
  add_executable(poly_cuda_hw_topo_test src/poly/cuda_hw_topo_test.cpp src/poly/cuda_hw_topo.cpp)
  target_include_directories(poly_cuda_hw_topo_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(poly_cuda_hw_topo_test PRIVATE Threads::Threads)
  if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906 AND DEFINED _strata_gpu_runtime_target)
    target_include_directories(poly_cuda_hw_topo_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(poly_cuda_hw_topo_test PRIVATE ${_strata_gpu_runtime_target})
  else()
    target_compile_definitions(poly_cuda_hw_topo_test PRIVATE STRATA_CUDA_HW_TOPO_NO_CUDA=1)
  endif()
  add_test(NAME poly_cuda_hw_topo_test COMMAND poly_cuda_hw_topo_test)
  add_executable(poly_muse_co_df2_plan_test src/poly/muse_co_df2_plan_test.cpp)
  target_include_directories(poly_muse_co_df2_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_muse_co_df2_plan_test COMMAND poly_muse_co_df2_plan_test)
  add_executable(poly_dspark_q8_test src/poly/dspark_q8_test.cpp)
  target_include_directories(poly_dspark_q8_test PRIVATE src/poly)
  add_test(NAME poly_dspark_q8_test COMMAND poly_dspark_q8_test)
  add_executable(poly_mtp_bf16_q8_test src/poly/mtp_bf16_q8_test.cpp)
  target_include_directories(poly_mtp_bf16_q8_test PRIVATE include src/poly)
  add_test(NAME poly_mtp_bf16_q8_test COMMAND poly_mtp_bf16_q8_test)
  add_executable(poly_mtp_draft_tier0_test src/poly/mtp_draft_tier0_test.cpp)
  target_include_directories(poly_mtp_draft_tier0_test PRIVATE src/poly)
  add_test(NAME poly_mtp_draft_tier0_test COMMAND poly_mtp_draft_tier0_test)
  add_executable(poly_metal_balanced_budget_test src/poly/metal_balanced_budget_test.cpp)
  target_include_directories(poly_metal_balanced_budget_test PRIVATE src/poly)
  add_test(NAME poly_metal_balanced_budget_test COMMAND poly_metal_balanced_budget_test)
  add_executable(poly_metal_uma_reclaim_test src/poly/metal_uma_reclaim_test.cpp)
  target_include_directories(poly_metal_uma_reclaim_test PRIVATE src/poly)
  add_test(NAME poly_metal_uma_reclaim_test COMMAND poly_metal_uma_reclaim_test)
  add_executable(poly_metal_hk_flat_prefill_test src/poly/qwen4_metal_flat_prefill_test.cpp)
  target_include_directories(poly_metal_hk_flat_prefill_test PRIVATE src/poly)
  add_test(NAME poly_metal_hk_flat_prefill_test COMMAND poly_metal_hk_flat_prefill_test)
  add_executable(poly_metal_keep_truncate_test src/poly/qwen4_metal_keep_truncate_test.cpp)
  target_include_directories(poly_metal_keep_truncate_test PRIVATE src/poly)
  add_test(NAME poly_metal_keep_truncate_test COMMAND poly_metal_keep_truncate_test)
  add_executable(poly_kv_cold_interleave_test src/poly/kv_cold_interleave_test.cpp)
  target_include_directories(poly_kv_cold_interleave_test PRIVATE src/poly)
  add_test(NAME poly_kv_cold_interleave_test COMMAND poly_kv_cold_interleave_test)
  add_executable(poly_kv_cold_io_pool_test src/poly/kv_cold_io_pool_test.cpp)
  target_include_directories(poly_kv_cold_io_pool_test PRIVATE src/poly)
  target_link_libraries(poly_kv_cold_io_pool_test PRIVATE Threads::Threads)
  add_test(NAME poly_kv_cold_io_pool_test COMMAND poly_kv_cold_io_pool_test)
  add_executable(poly_metal_fast_load_test src/poly/metal_fast_load_test.cpp)
  target_include_directories(poly_metal_fast_load_test PRIVATE src/poly)
  add_test(NAME poly_metal_fast_load_test COMMAND poly_metal_fast_load_test)
  add_executable(poly_qwen4_hk_prefill_test src/poly/qwen4_hk_prefill_test.cpp)
  target_include_directories(poly_qwen4_hk_prefill_test PRIVATE src/poly)
  add_test(NAME poly_qwen4_hk_prefill_test COMMAND poly_qwen4_hk_prefill_test)
  add_executable(poly_cpu_topology_test src/poly/cpu_topology_test.cpp)
  target_include_directories(poly_cpu_topology_test PRIVATE include)
  add_test(NAME poly_cpu_topology_test COMMAND poly_cpu_topology_test)
  add_executable(poly_cover_rollback_order_test src/poly/cover_rollback_order_test.cpp)
  target_include_directories(poly_cover_rollback_order_test PRIVATE include)
  add_test(NAME poly_cover_rollback_order_test COMMAND poly_cover_rollback_order_test)
  add_executable(sparse_logits_test src/poly/sparse_logits_test.cpp)
  target_include_directories(sparse_logits_test PRIVATE src/poly)
  add_test(NAME sparse_logits_test COMMAND sparse_logits_test)
  add_executable(poly_host_res_alloc_test src/poly/host_res_alloc_test.cpp)
  target_include_directories(poly_host_res_alloc_test PRIVATE src/poly)
  add_test(NAME poly_host_res_alloc_test COMMAND poly_host_res_alloc_test)
  add_executable(canon_wkey_test src/poly/canon_wkey_test.cpp)
  target_include_directories(canon_wkey_test PRIVATE src/poly)
  add_test(NAME canon_wkey_test COMMAND canon_wkey_test)
  add_executable(bf16_tc_decode_host_test src/poly/bf16_tc_decode_host_test.cpp)
  target_include_directories(bf16_tc_decode_host_test PRIVATE src/poly)
  add_test(NAME bf16_tc_decode_host_test COMMAND bf16_tc_decode_host_test)
  add_executable(poly_host_ram_guard_policy_test src/poly/host_ram_guard_policy_test.cpp)
  target_include_directories(poly_host_ram_guard_policy_test PRIVATE src/poly)
  add_test(NAME poly_host_ram_guard_policy_test COMMAND poly_host_ram_guard_policy_test)
  add_executable(poly_phase_prof_test src/poly/phase_prof_test.cpp)
  target_include_directories(poly_phase_prof_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/metal/src/poly)
  target_link_libraries(poly_phase_prof_test PRIVATE Threads::Threads)
  add_test(NAME poly_phase_prof_test COMMAND poly_phase_prof_test)
  add_executable(poly_metal_bell_adapt_test metal/src/poly/metal_bell_adapt_test.cpp)
  target_include_directories(poly_metal_bell_adapt_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/metal/src/poly)
  add_test(NAME poly_metal_bell_adapt_test COMMAND poly_metal_bell_adapt_test)
  if(NOT MSVC)
    add_executable(poly_metal_compat_fp16_test src/poly/metal_compat_fp16_test.cpp)
    target_include_directories(poly_metal_compat_fp16_test PRIVATE metal/include)
    add_test(NAME poly_metal_compat_fp16_test COMMAND poly_metal_compat_fp16_test)
  endif()

endif()

if(STRATA_BUILD_POLY)
  # Clang turns ggml-cpu's i-quant grid lookups (_mm256_set_epi32 of eight table loads, IQ2_*/IQ3_*) into
  # vpgatherdd, which Intel's Gather Data Sampling microcode mitigation (2023) made slow on Skylake to Tiger Lake.
  # -mno-gather keeps them scalar loads: the same values, so the same products.  On an i9-9980HK (Windows, ROCm's
  # clang, one thread) a 2048-value IQ2_S row went from 500 to 183 ns and an IQ3_XXS row from 978 to 269 ns;
  # IQ4_XS, Q3_K and Q8_0 rows did not move.  On by default only where a GNU-style clang compiles ggml-cpu for
  # x86-64 on an Intel CPU (the Windows HIP build on one: the engine is compiled on the PC it runs on); it was not
  # measured on an AMD CPU or on an Intel one newer than Tiger Lake.  -DSTRATA_CPU_NO_GATHER=ON / OFF sets it.
  set(_strata_no_gather_default OFF)
  if(CMAKE_C_COMPILER_ID STREQUAL "Clang" AND NOT CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" AND
     CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|amd64)$" AND NOT STRATA_ISA_FLOOR)
    cmake_host_system_information(RESULT _strata_host_cpu QUERY PROCESSOR_DESCRIPTION)
    include(CheckCCompilerFlag)
    check_c_compiler_flag(-mno-gather STRATA_HAVE_MNO_GATHER)
    if(STRATA_HAVE_MNO_GATHER AND _strata_host_cpu MATCHES "GenuineIntel")
      set(_strata_no_gather_default ON)
    endif()
  endif()
  option(STRATA_CPU_NO_GATHER "Compile ggml-cpu with -mno-gather (scalar table loads in place of gathers)"
         ${_strata_no_gather_default})
  if(STRATA_CPU_NO_GATHER AND TARGET ggml-cpu)
    message(STATUS "ggml-cpu: -mno-gather (STRATA_CPU_NO_GATHER)")
    target_compile_options(ggml-cpu PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-mno-gather>)
  endif()
endif()

# The opt-in lifecycle is a host-only test, including on non-CUDA builds.
if(STRATA_BUILD_TESTS)
  add_executable(poly_bell_limits_test src/poly/bell_limits_test.cpp)
  add_test(NAME poly_bell_limits_test COMMAND poly_bell_limits_test)
  add_executable(poly_metal_batch_df2_policy_test src/poly/metal_batch_df2_policy_test.cpp)
  add_test(NAME poly_metal_batch_df2_policy_test COMMAND poly_metal_batch_df2_policy_test)
  add_executable(poly_cuda_batch_mtp_policy_test src/poly/cuda_batch_mtp_policy_test.cpp)
  add_test(NAME poly_cuda_batch_mtp_policy_test COMMAND poly_cuda_batch_mtp_policy_test)
  add_executable(poly_cuda_sm120_decode_opt_policy_test src/poly/cuda_sm120_decode_opt_policy_test.cpp
                                                        src/poly/cuda_hw_topo.cpp)
  target_include_directories(poly_cuda_sm120_decode_opt_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(poly_cuda_sm120_decode_opt_policy_test PRIVATE Threads::Threads)
  if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906 AND DEFINED _strata_gpu_runtime_target)
    target_include_directories(poly_cuda_sm120_decode_opt_policy_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(poly_cuda_sm120_decode_opt_policy_test PRIVATE ${_strata_gpu_runtime_target})
  else()
    target_compile_definitions(poly_cuda_sm120_decode_opt_policy_test PRIVATE STRATA_CUDA_HW_TOPO_NO_CUDA=1)
  endif()
  add_test(NAME poly_cuda_sm120_decode_opt_policy_test COMMAND poly_cuda_sm120_decode_opt_policy_test)
  add_executable(poly_demote_reclaim_test src/poly/demote_reclaim_test.cpp)
  add_test(NAME poly_demote_reclaim_test COMMAND poly_demote_reclaim_test)
  add_executable(poly_bell_obs_test src/poly/bell_obs_test.cpp)
  add_test(NAME poly_bell_obs_test COMMAND poly_bell_obs_test)
  add_executable(poly_pinned_upload_test src/poly/pinned_upload_test.cpp)
  add_test(NAME poly_pinned_upload_test COMMAND poly_pinned_upload_test)
  add_executable(poly_hip_value_split_policy_test src/poly/hip_value_split_policy_test.cpp)
  add_test(NAME poly_hip_value_split_policy_test COMMAND poly_hip_value_split_policy_test)
  add_executable(poly_nvfp4_swiglu_fuse_policy_test src/poly/nvfp4_swiglu_fuse_policy_test.cpp)
  add_test(NAME poly_nvfp4_swiglu_fuse_policy_test COMMAND poly_nvfp4_swiglu_fuse_policy_test)
  add_executable(poly_q8_tma_bk64_policy_test src/poly/prefill_q8_tma_bk64_policy_test.cpp)
  add_test(NAME poly_q8_tma_bk64_policy_test COMMAND poly_q8_tma_bk64_policy_test)
  add_executable(poly_draft_graph_policy_test src/poly/draft_graph_policy_test.cpp)
  add_test(NAME poly_draft_graph_policy_test COMMAND poly_draft_graph_policy_test)
  add_executable(poly_mtp_host_io_policy_test src/poly/mtp_host_io_policy_test.cpp)
  target_include_directories(poly_mtp_host_io_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_mtp_host_io_policy_test COMMAND poly_mtp_host_io_policy_test)
  add_executable(poly_shared_hn_scratch_test src/poly/shared_hn_scratch_test.cpp)
  add_test(NAME poly_shared_hn_scratch_test COMMAND poly_shared_hn_scratch_test)
  add_executable(poly_dense_tc_note_policy_test src/poly/dense_tc_note_policy_test.cpp)
  add_test(NAME poly_dense_tc_note_policy_test COMMAND poly_dense_tc_note_policy_test)
  add_executable(poly_mirror_swap_policy_test src/poly/mirror_swap_policy_test.cpp)
  add_test(NAME poly_mirror_swap_policy_test COMMAND poly_mirror_swap_policy_test)
  add_executable(poly_gr_q8_pair_policy_test src/poly/gr_q8_pair_policy_test.cpp)
  add_test(NAME poly_gr_q8_pair_policy_test COMMAND poly_gr_q8_pair_policy_test)
  add_executable(poly_gr_norm_q8_policy_test src/poly/gr_norm_q8_policy_test.cpp)
  add_test(NAME poly_gr_norm_q8_policy_test COMMAND poly_gr_norm_q8_policy_test)
  add_executable(poly_cuda_pb_trim_policy_test src/poly/cuda_pb_trim_policy_test.cpp)
  target_include_directories(poly_cuda_pb_trim_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_cuda_pb_trim_policy_test COMMAND poly_cuda_pb_trim_policy_test)
  add_executable(poly_hc_fp8_gr_opt_policy_test src/poly/hc_fp8_gr_opt_policy_test.cpp)
  target_include_directories(poly_hc_fp8_gr_opt_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_hc_fp8_gr_opt_policy_test COMMAND poly_hc_fp8_gr_opt_policy_test)
  add_test(NAME poly_hc_fp8_gr_opt_policy_test_on COMMAND poly_hc_fp8_gr_opt_policy_test --expect-on)
  add_executable(poly_device_pick_test src/poly/device_pick_test.cpp)
  add_test(NAME poly_device_pick_test COMMAND poly_device_pick_test)
  add_executable(poly_gdn_mma_control_test src/poly/gdn_mma_control_test.cpp)
  add_test(NAME poly_gdn_mma_control_test COMMAND poly_gdn_mma_control_test)
  add_executable(poly_gdn_lazy_commit_test src/poly/gdn_lazy_commit_test.cpp)
  target_include_directories(poly_gdn_lazy_commit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_gdn_lazy_commit_test COMMAND poly_gdn_lazy_commit_test)
  add_executable(poly_q35_scratch_arena_test src/poly/q35_scratch_arena_test.cpp)
  add_test(NAME poly_q35_scratch_arena_test COMMAND poly_q35_scratch_arena_test)
  add_executable(poly_stage_rest_coalesce_test src/poly/stage_rest_coalesce_test.cpp)
  target_include_directories(poly_stage_rest_coalesce_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_stage_rest_coalesce_test COMMAND poly_stage_rest_coalesce_test)
  add_executable(poly_swap_accept_accounting_test src/poly/swap_accept_accounting_test.cpp)
  target_include_directories(poly_swap_accept_accounting_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_swap_accept_accounting_test COMMAND poly_swap_accept_accounting_test)
  add_executable(poly_split_plan_test src/poly/split_plan_test.cpp)
  add_test(NAME poly_split_plan_test COMMAND poly_split_plan_test)
  add_executable(poly_split_step_graph_test src/poly/split_step_graph_test.cpp)
  target_include_directories(poly_split_step_graph_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_split_step_graph_test COMMAND poly_split_step_graph_test)
  add_executable(poly_split_ro_verify_test src/poly/split_ro_verify_test.cpp)
  target_include_directories(poly_split_ro_verify_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_split_ro_verify_test COMMAND poly_split_ro_verify_test)
  add_executable(poly_split_batch_mtp_test src/poly/split_batch_mtp_test.cpp)
  target_include_directories(poly_split_batch_mtp_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_split_batch_mtp_test COMMAND poly_split_batch_mtp_test)
  add_executable(poly_split_dflash2_test src/poly/split_dflash2_test.cpp)
  target_include_directories(poly_split_dflash2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_split_dflash2_test COMMAND poly_split_dflash2_test)
  # the column Qwen3Next takes out of the file's fused beta/alpha (qwen3next.hpp), replayed against the steps of
  # llama.cpp's graph on labelled columns: host only, no engine, no GPU, no model file
  add_executable(poly_qwen3next_ba_test src/poly/qwen3next_test.cpp)
  target_include_directories(poly_qwen3next_ba_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME poly_qwen3next_ba_test COMMAND poly_qwen3next_ba_test)
  add_executable(poly_basinkv_host_test src/poly/basinkv_host_test.cpp src/poly/basinkv.cpp)
  target_compile_definitions(poly_basinkv_host_test PRIVATE STRATA_BASINKV_HOST_ONLY=1)
  add_test(NAME poly_basinkv_host_test COMMAND poly_basinkv_host_test)
  add_executable(poly_hk_chunked_mirror_test src/poly/hk_chunked_mirror_test.cpp)
  target_include_directories(poly_hk_chunked_mirror_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_hk_chunked_mirror_test COMMAND poly_hk_chunked_mirror_test)
  find_package(Threads REQUIRED)
  add_executable(poly_hk_slab_pool_test src/poly/hk_slab_pool_test.cpp)
  target_include_directories(poly_hk_slab_pool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(poly_hk_slab_pool_test PRIVATE Threads::Threads)
  add_test(NAME poly_hk_slab_pool_test COMMAND poly_hk_slab_pool_test)
  add_executable(poly_cuda_hk_flat_prefill_test src/poly/cuda_hk_flat_prefill_test.cpp src/poly/cuda_hw_topo.cpp)
  target_include_directories(poly_cuda_hk_flat_prefill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(poly_cuda_hk_flat_prefill_test PRIVATE Threads::Threads)
  if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906 AND DEFINED _strata_gpu_runtime_target)
    target_include_directories(poly_cuda_hk_flat_prefill_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(poly_cuda_hk_flat_prefill_test PRIVATE ${_strata_gpu_runtime_target})
  else()
    target_compile_definitions(poly_cuda_hk_flat_prefill_test PRIVATE STRATA_CUDA_HW_TOPO_NO_CUDA=1)
  endif()
  add_test(NAME poly_cuda_hk_flat_prefill_test COMMAND poly_cuda_hk_flat_prefill_test)
  add_executable(poly_grammar_test src/poly/grammar_test.cpp src/poly/grammar.cpp)
  target_include_directories(poly_grammar_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(poly_grammar_test PRIVATE strata_poly_xgrammar Threads::Threads)
  add_test(NAME poly_grammar_test COMMAND poly_grammar_test)
  add_executable(think_budget_test src/poly/think_budget_test.cpp)
  target_include_directories(think_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(think_budget_test PRIVATE Threads::Threads)
  add_test(NAME think_budget_test COMMAND think_budget_test)
  add_executable(engine_snap_and_budget_test src/poly/engine_snap_and_budget_test.cpp)
  target_include_directories(engine_snap_and_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(engine_snap_and_budget_test PRIVATE Threads::Threads)
  add_test(NAME engine_snap_and_budget_test COMMAND engine_snap_and_budget_test)
  add_executable(sampler_guard_test src/poly/sampler_guard_test.cpp)
  target_include_directories(sampler_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(sampler_guard_test PRIVATE Threads::Threads)
  add_test(NAME sampler_guard_test COMMAND sampler_guard_test)
  add_executable(sampler_fast_topp_test src/poly/sampler_fast_topp_test.cpp)
  target_include_directories(sampler_fast_topp_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(sampler_fast_topp_test PRIVATE Threads::Threads)
  add_test(NAME sampler_fast_topp_test COMMAND sampler_fast_topp_test)
  add_executable(sampler_pen_from_test src/poly/sampler_pen_from_test.cpp)
  target_include_directories(sampler_pen_from_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(sampler_pen_from_test PRIVATE Threads::Threads)
  add_test(NAME sampler_pen_from_test COMMAND sampler_pen_from_test)
  add_executable(poly_join_guard_test src/poly/join_guard_test.cpp)
  target_include_directories(poly_join_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(poly_join_guard_test PRIVATE Threads::Threads)
  add_test(NAME poly_join_guard_test COMMAND poly_join_guard_test)
  add_executable(poly_session_file_io_test src/poly/session_file_io_test.cpp)
  target_include_directories(poly_session_file_io_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                               ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  if(WIN32)
    target_link_libraries(poly_session_file_io_test PRIVATE advapi32)
  endif()
  add_test(NAME poly_session_file_io_test COMMAND poly_session_file_io_test)
endif()

# Shared prepared-input GDN recurrence on the tensor cores (gdn_mma_tiles.cuh has the tiles it takes from llama.cpp's
# mma.cuh). Either engine may link this library; the Poly Qwen35 adapter is the one caller so far. Keep FP32/BF16
# hi+lo math separate from the MMQ targets' -use_fast_math compilation options.
if(STRATA_BUILD_POLY AND STRATA_NATIVE_EXPERTS AND STRATA_ENABLE_CUDA)
  _strata_poly_filter_cuda_archs(_strata_poly_sm80_archs 80 OFF)
  add_library(strata_gdn_mma STATIC src/kernels/cuda/gdn_mma.cu)
  if(_strata_poly_sm80_archs AND NOT STRATA_EXPERIMENTAL_SM60)
    set_target_properties(strata_gdn_mma PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_archs}")
  endif()
  target_include_directories(strata_gdn_mma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(strata_gdn_mma PRIVATE ${_strata_gpu_runtime_target})
  if(STRATA_BUILD_TESTS)
    add_executable(poly_gdn_mma_policy_test src/kernels/gdn_mma_policy_test.cpp)
    target_include_directories(poly_gdn_mma_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME poly_gdn_mma_policy_test COMMAND poly_gdn_mma_policy_test)
    add_executable(gdn_mma_test src/kernels/gdn_mma_test.cu)
    target_link_libraries(gdn_mma_test PRIVATE strata_gdn_mma ${_strata_gpu_runtime_target})
    add_test(NAME gdn_mma_test COMMAND gdn_mma_test)
    set_tests_properties(gdn_mma_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()

# ---- strata-poly: GLM 5.3 Flash (llama.cpp's glm5-next), read from its GGUF ----
#
# A second engine beside `strata`.  It shares the quantized matvec kernels, the grouped prompt kernel, the quant
# layer and the GGUF reader.  On HIP it is the same CUDA-shaped code through the hip_compat headers (the wave32
# RDNA backend; gfx906's wave64 compat layer is not supported here).
if(STRATA_BUILD_POLY AND STRATA_NATIVE_EXPERTS AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND NOT STRATA_HIP_GFX906)
  if(STRATA_ENABLE_CUDA)
    _strata_poly_filter_cuda_archs(_strata_poly_sm120_archs 120 ON)
    _strata_poly_filter_cuda_archs(_strata_poly_sm100_archs 100 OFF)
    _strata_poly_filter_cuda_archs(_strata_poly_sm90_archs 90 OFF)
    _strata_poly_filter_cuda_archs(_strata_poly_sm89_12xa_archs 89 ON)
    _strata_poly_filter_cuda_archs_exact(_strata_poly_sm89_only_archs 89)
    _strata_poly_filter_cuda_archs(_strata_poly_sm80_12xa_archs 80 ON)
    _strata_poly_filter_cuda_archs(_strata_poly_sm80_archs 80 OFF)
  endif()
  set(_strata_poly_upstream_lib strata_kernels)
  if(STRATA_POLY_MINIMAL_UPSTREAM)
    add_library(strata_poly_upstream_min STATIC EXCLUDE_FROM_ALL
      src/kernels/cuda/native_mmvq.cu
      src/kernels/cuda/rdna_mmvq.cu
      src/kernels/cuda/iq_kernels.cu
      src/kernels/cuda/i8_mma.cu
      src/kernels/cuda/dense_i8_tc.cu
      src/kernels/cuda/dequant_bf16.cu
      src/kernels/cuda/cvec.cu
      src/poly/pdl_minimal.cu
      src/ngram/ple_reader.cpp
      src/platform/direct_file.cpp
      src/platform/memory.cpp
      src/platform/io_priority.cpp)
    if(STRATA_ENABLE_HIP)
      set_source_files_properties(src/poly/pdl_minimal.cu src/core/device.cu PROPERTIES LANGUAGE HIP)
      target_sources(strata_poly_upstream_min PRIVATE
        src/core/device.cu
        src/kernels/cuda/nvfp4_decode_sm120_absent.cpp
        src/kernels/hip/hip_unsloth_wmma.cu
        src/kernels/hip/hip_unsloth_dp4a.cu)
    else()
      set(_strata_poly_nvfp4_archs)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        set(_strata_poly_arch_scan ${CMAKE_CUDA_ARCHITECTURES})
        if("native" IN_LIST _strata_poly_arch_scan AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
          list(APPEND _strata_poly_arch_scan ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
        endif()
        foreach(_a IN LISTS _strata_poly_arch_scan)
          if(_a STREQUAL "all" OR _a STREQUAL "all-major")
            list(APPEND _strata_poly_nvfp4_archs 120a-real 121a-real)
          else()
            string(REGEX REPLACE "(a|-.*$)" "" _base "${_a}")
            if(_base STREQUAL "120")
              list(APPEND _strata_poly_nvfp4_archs 120a-real)
            elseif(_base STREQUAL "121")
              list(APPEND _strata_poly_nvfp4_archs 121a-real)
            endif()
          endif()
        endforeach()
        list(REMOVE_DUPLICATES _strata_poly_nvfp4_archs)
      endif()
      if(_strata_poly_nvfp4_archs)
        add_library(strata_poly_nvfp4_decode_sm120 OBJECT EXCLUDE_FROM_ALL src/kernels/cuda/nvfp4_decode_sm120.cu)
        set_target_properties(strata_poly_nvfp4_decode_sm120 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_nvfp4_archs}")
        target_include_directories(strata_poly_nvfp4_decode_sm120 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml
                                                                  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_options(strata_poly_nvfp4_decode_sm120 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
        if(MSVC)
          target_compile_options(strata_poly_nvfp4_decode_sm120 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
        endif()
        target_sources(strata_poly_upstream_min PRIVATE $<TARGET_OBJECTS:strata_poly_nvfp4_decode_sm120>)
      else()
        target_sources(strata_poly_upstream_min PRIVATE src/kernels/cuda/nvfp4_decode_sm120_absent.cpp)
      endif()
    endif()
    target_include_directories(strata_poly_upstream_min PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml
                                                                ${_strata_gpu_include_directories})
    target_compile_definitions(strata_poly_upstream_min PUBLIC STRATA_HAVE_DFLASH2=1)
    find_package(Threads REQUIRED)
    target_link_libraries(strata_poly_upstream_min PUBLIC strata_plan strata_artifact strata_quant strata_warnings
                                                          ${_strata_gpu_runtime_target} ${CMAKE_DL_LIBS} Threads::Threads)
    set(_strata_poly_upstream_lib strata_poly_upstream_min)
    message(STATUS "strata-poly: minimal upstream kernel library enabled (STRATA_POLY_MINIMAL_UPSTREAM=ON)")
  endif()

  if(STRATA_POLY_MMQ)
  # The prompt path's quantized products: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the types the model's
  # GGUFs keep their matrices in (the list in src/poly/mmq.cu), compiled from the given checkout.  A library of its
  # own: `strata` has no MMQ.
  set(_strata_gg ${_strata_ggml_root}/ggml)
  set(_strata_ggml_cuda ${_strata_gg}/src/ggml-cuda)
  # Navi 12 / Navi 14 (gfx1011, gfx1012) have the signed dot4 that llama.cpp's ggml_cuda_dp4a leaves to RDNA1's SDWA
  # sequence (its vendors/hip.h counts gfx1012 as RDNA1); include/strata/hip_compat/intrinsics.hpp has the
  # measurement.  A HIP build for either has the checkout's common.cuh take __builtin_amdgcn_sdot4 there as well: the
  # same products.  The checkout is downloaded, not part of this tree, so it is patched here, once, by its exact line;
  # STRATA_GFX1012_SDWA_DOT=ON (cmake/hip_backend.cmake) leaves it as it is.
  if(STRATA_ENABLE_HIP AND CMAKE_HIP_ARCHITECTURES MATCHES "gfx101[12]" AND NOT STRATA_GFX1012_SDWA_DOT)
    set(_strata_cc ${_strata_ggml_cuda}/common.cuh)
    file(READ ${_strata_cc} _strata_cc_text)
    set(_strata_cc_old "#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__)\n    c = __builtin_amdgcn_sdot4")
    set(_strata_cc_new "#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__) || defined(__gfx1011__) || defined(__gfx1012__)\n    c = __builtin_amdgcn_sdot4")
    string(FIND "${_strata_cc_text}" "${_strata_cc_old}" _strata_cc_at)
    if(_strata_cc_at GREATER -1)
      string(REPLACE "${_strata_cc_old}" "${_strata_cc_new}" _strata_cc_text "${_strata_cc_text}")
      file(WRITE ${_strata_cc} "${_strata_cc_text}")
      message(STATUS "gfx1011/gfx1012: ${_strata_cc}'s ggml_cuda_dp4a takes the signed dot4")
    endif()
  endif()
  set(_strata_poly_mmq_instances "")
  foreach(_t q4_0 q4_1 q5_0 q5_1 q8_0 q2_k q3_k q4_k q5_k q6_k iq1_s iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl
             iq4_xs)
    list(APPEND _strata_poly_mmq_instances ${_strata_ggml_cuda}/template-instances/mmq-instance-${_t}.cu)
  endforeach()
  # MXFP4 and NVFP4: on RTX 50 llama.cpp's tiles use the FP4 MMA with block scales, which exists only in the
  # arch-specific target, so on CUDA their instances alone are built with 12x -> 12xa, as Strata's W4A4 unit is.  A
  # Blackwell other than 12.0 has no image of them, and Mmq::fits() leaves MXFP4 out there.  NVFP4 takes this
  # instance only on a 12.0 card with STRATA_PREFILL_NVFP4=w4a4; otherwise its tiles are mmq_nvfp4.cu's int8 ones,
  # built for the architectures as given.  On HIP there is no NVFP4 prompt product.
  set(_strata_poly_mxfp4 ${_strata_ggml_cuda}/template-instances/mmq-instance-mxfp4.cu)
  if(STRATA_ENABLE_HIP)
    list(APPEND _strata_poly_mmq_instances ${_strata_poly_mxfp4})
  else()
    list(APPEND _strata_poly_mxfp4 ${_strata_ggml_cuda}/template-instances/mmq-instance-nvfp4.cu)
    list(APPEND _strata_poly_mmq_instances src/poly/mmq_nvfp4.cu)
    set(_strata_poly_fp4_archs ${CMAKE_CUDA_ARCHITECTURES})
    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(strata_poly_mmq_mxfp4 OBJECT ${_strata_poly_mxfp4})
    set_target_properties(strata_poly_mmq_mxfp4 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_fp4_archs}")
    target_include_directories(strata_poly_mmq_mxfp4 PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_ggml_cuda})
    target_compile_options(strata_poly_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(strata_poly_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    list(APPEND _strata_poly_mmq_instances $<TARGET_OBJECTS:strata_poly_mmq_mxfp4>)
  endif()
  if(STRATA_ENABLE_HIP)
    # CMake does not infer HIP from the .cu suffixes outside src/ (and drops a .cu source it has no language
    # for), and ggml's MMQ sources take its native HIP path (vendors/hip.h) instead of the hip_compat headers.
    set_source_files_properties(${_strata_ggml_cuda}/quantize.cu ${_strata_poly_mmq_instances} PROPERTIES LANGUAGE HIP)
  endif()
  add_library(strata_poly_mmq STATIC src/poly/mmq.cu src/poly/fattn.cu src/poly/ggml_cuda_host.cu ${_strata_ggml_cuda}/quantize.cu
              ${_strata_poly_mmq_instances})
  target_include_directories(strata_poly_mmq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_ggml_cuda}
                                                    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(strata_poly_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  if(MSVC)
    target_compile_options(strata_poly_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
  endif()
  if(STRATA_ENABLE_HIP)
    target_compile_definitions(strata_poly_mmq PRIVATE GGML_USE_HIP=1)
    target_link_libraries(strata_poly_mmq PUBLIC ggml-base hip::host)
  else()
    target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_NVFP4=1)
    target_link_libraries(strata_poly_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})
  endif()

  else()
    # Strata's own kernels (mmq_own.cu); fattn.cu takes llama.cpp's prompt kernel from fattn_mma_d256.cuh, a copy cut
    # down to its shapes, and needs no llama.cpp headers
    add_library(strata_poly_mmq STATIC src/poly/mmq_own.cu src/poly/i8_quantize_slice.cu src/poly/fattn.cu)
    target_include_directories(strata_poly_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_OWN=1)
    target_link_libraries(strata_poly_mmq PUBLIC ${_strata_poly_upstream_lib} ${_strata_gpu_runtime_target})
    if(STRATA_ENABLE_HIP)
      target_sources(strata_poly_mmq PRIVATE src/poly/mmq_hip_wmma.cu src/poly/mmq_hip_f16_wmma.cu)
      set_source_files_properties(src/poly/mmq_hip_f16_wmma.cu PROPERTIES
        COMPILE_OPTIONS "-ffast-math;-fno-finite-math-only")
      target_compile_definitions(strata_poly_mmq PUBLIC STRATA_POLY_HIP_K128=1 STRATA_POLY_HIP_F16_WMMA=1)
      target_compile_definitions(strata_poly_mmq PRIVATE GGML_USE_HIP=1)   # fattn.cu: no kernel of either kind on HIP
    else()
      # fattn.cu with the arithmetic the llama.cpp build compiles it with (expf as __expf, approximate division,
      # denormals flushed): the prompt kernel's sums are then the MMQ build's to the bit, and so are the decode
      # kernels', as in 0.1.45-poly.10.  The file alone: mmq_own.cu keeps its own options.
      set_source_files_properties(src/poly/fattn.cu PROPERTIES COMPILE_OPTIONS --use_fast_math)
      # STRATA_PREFILL_NVFP4=w4a4x2's products (mmq_nvfp4_x2.cu) and Blackwell grouped MoE-NVFP4
      # (moe_nvfp4_sm120.cu): block-scaled FP4 MMA exists only on sm_120a+, so narrow strictly to
      # _strata_poly_sm120_archs and omit cleanly on pre-SM120 builds.
      if(_strata_poly_sm120_archs)
        add_library(strata_poly_nvfp4_x2 OBJECT src/poly/mmq_nvfp4_x2.cu src/poly/mmq_nvfp4_x2_sm120.cu)
        set_target_properties(strata_poly_nvfp4_x2 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm120_archs}")
        target_sources(strata_poly_mmq PRIVATE $<TARGET_OBJECTS:strata_poly_nvfp4_x2>)
        target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_X2=1)

        add_library(strata_poly_moe_nvfp4_sm120 OBJECT src/poly/moe_nvfp4_sm120.cu)
        set_target_properties(strata_poly_moe_nvfp4_sm120 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm120_archs}")
        target_include_directories(strata_poly_moe_nvfp4_sm120 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
        target_compile_definitions(strata_poly_moe_nvfp4_sm120 PRIVATE STRATA_POLY_MOE_NVFP4_SM120=1)
        target_sources(strata_poly_mmq PRIVATE $<TARGET_OBJECTS:strata_poly_moe_nvfp4_sm120>)
        target_compile_definitions(strata_poly_mmq PUBLIC STRATA_POLY_MOE_NVFP4_SM120=1)
      endif()

      if(_strata_poly_sm89_only_archs)
        add_library(strata_poly_nvfp4_ada OBJECT src/poly/mmq_nvfp4_ada.cu src/poly/mmq_nvfp4_ada_v2.cu)
        set_target_properties(strata_poly_nvfp4_ada PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm89_only_archs}")
        target_include_directories(strata_poly_nvfp4_ada PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
      else()
        _strata_poly_write_stub_cpp(_nvfp4_ada_stub mmq_nvfp4_ada STRATA_POLY_NO_NVFP4_ADA_CUDA 1 mmq_nvfp4_ada.cu)
        add_library(strata_poly_nvfp4_ada OBJECT "${_nvfp4_ada_stub}")
        target_include_directories(strata_poly_nvfp4_ada PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
      endif()
      target_compile_definitions(strata_poly_nvfp4_ada PRIVATE STRATA_POLY_NVFP4_ADA=1)
      if(TARGET strata_poly_nvfp4_x2)
        target_compile_definitions(strata_poly_nvfp4_ada PRIVATE STRATA_POLY_X2=1)
      endif()
      target_sources(strata_poly_mmq PRIVATE $<TARGET_OBJECTS:strata_poly_nvfp4_ada>)
      target_compile_definitions(strata_poly_mmq PUBLIC STRATA_POLY_NVFP4_ADA=1)
    endif()
  endif()

  # Poly-owned 2-launch fused MoE grouped kernels (STRATA_POLY_MOE_FUSED=1, opt-in) + CUDA SM80+ hybrid
  # Hot-TC / Cold-SIMT path (STRATA_POLY_CUDA_MOE_HYBRID_TC=1, opt-in): compiled once and linked by strata-poly
  # and its engine tests via strata_poly_mmq.
  set(_strata_poly_moe_grouped_srcs
      src/poly/moe_grouped.cu
      src/poly/moe_grouped_kquant.cu
      src/poly/moe_grouped_iq2.cu
      src/poly/moe_grouped_iq13.cu)
  if(STRATA_ENABLE_CUDA)
    if(_strata_poly_sm80_archs)
      add_library(strata_poly_moe_grouped_tc_obj OBJECT src/poly/moe_grouped_tc.cu)
      set_target_properties(strata_poly_moe_grouped_tc_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_archs}")
      target_include_directories(strata_poly_moe_grouped_tc_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                        ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                        ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_moe_grouped_tc_stub moe_grouped_tc STRATA_POLY_NO_SM80_CUDA 1 moe_grouped_tc.cu)
      add_library(strata_poly_moe_grouped_tc_obj OBJECT "${_moe_grouped_tc_stub}")
      target_include_directories(strata_poly_moe_grouped_tc_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                        ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    add_library(strata_poly_moe_grouped STATIC ${_strata_poly_moe_grouped_srcs}
                                               $<TARGET_OBJECTS:strata_poly_moe_grouped_tc_obj>)
  else()
    add_library(strata_poly_moe_grouped STATIC ${_strata_poly_moe_grouped_srcs} src/poly/moe_grouped_tc.cu)
  endif()
  target_include_directories(strata_poly_moe_grouped PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
    # Splitting moe_grouped into 4 shards drops each TU below nvcc's auto-compress fatbin threshold;
    # force cubin compression so binary/release archive size stays at or below the pre-split monolith.
    target_compile_options(strata_poly_moe_grouped PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-all>)
  endif()
  target_link_libraries(strata_poly_moe_grouped PUBLIC ${_strata_poly_upstream_lib} ${_strata_gpu_runtime_target})
  target_link_libraries(strata_poly_mmq PUBLIC strata_poly_moe_grouped)

  # Poly-owned IQ CPU expert dots: 2-4 activation rows for IQ2_XS, 8-token AVX2 / AVX-VNNI / AVX-512 VNNI+VBMI,
  # and 4-weight-row + exact zero-skipping sparse-down AVX2 / AVX-VNNI kernels for NemoChonk / MoE.
  if(STRATA_CPU_X86)
    add_library(strata_poly_cpu_iq8 STATIC src/poly/cpu_iq_avx2_8row.cpp src/poly/cpu_iq2xs_avx2.cpp
                                       src/poly/cpu_mxfp4_avx512.cpp src/poly/cpu_nemo_avx2.cpp)
    target_include_directories(strata_poly_cpu_iq8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(strata_poly_cpu_iq8 PUBLIC STRATA_POLY_HAVE_CPU_IQ8=1
                                                           STRATA_POLY_HAVE_CPU_MXFP4_AVX512=1
                                                           STRATA_POLY_HAVE_CPU_NEMO_X4=1)
    set_property(SOURCE src/poly/cpu_experts.cpp APPEND PROPERTY COMPILE_DEFINITIONS STRATA_POLY_HAVE_IQ2XS_AVX2=1)
    include(CheckCXXCompilerFlag)
    if(MSVC)
      set_source_files_properties(src/poly/cpu_iq_avx2_8row.cpp src/poly/cpu_iq2xs_avx2.cpp
                                  src/poly/cpu_nemo_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set_source_files_properties(src/poly/cpu_mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni")
      else()
        set_source_files_properties(src/poly/cpu_mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
      endif()
      target_sources(strata_poly_cpu_iq8 PRIVATE src/poly/cpu_iq_avxvnni_8row.cpp src/poly/cpu_nemo_avxvnni.cpp
                                                 src/poly/cpu_iq_avx512vnni_8row.cpp
                                                 src/poly/cpu_iq3_fast_avx512.cpp)
      target_compile_definitions(strata_poly_cpu_iq8 PUBLIC STRATA_POLY_HAVE_CPU_IQ8_VNNI=1 STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI=1)
      if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set_source_files_properties(src/poly/cpu_iq_avxvnni_8row.cpp src/poly/cpu_nemo_avxvnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/clang:-mavxvnni")
        set_source_files_properties(src/poly/cpu_iq_avx512vnni_8row.cpp src/poly/cpu_iq3_fast_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni;/clang:-mavx512vbmi")
      else()
        set_source_files_properties(src/poly/cpu_iq_avxvnni_8row.cpp src/poly/cpu_nemo_avxvnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties(src/poly/cpu_iq_avx512vnni_8row.cpp src/poly/cpu_iq3_fast_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
      endif()
    else()
      set_source_files_properties(src/poly/cpu_iq_avx2_8row.cpp src/poly/cpu_iq2xs_avx2.cpp
                                  src/poly/cpu_nemo_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
      set_source_files_properties(src/poly/cpu_mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                  "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=fast")
      check_cxx_compiler_flag(-mavxvnni STRATA_POLY_HAS_MAVXVNNI)
      if(STRATA_POLY_HAS_MAVXVNNI)
        target_sources(strata_poly_cpu_iq8 PRIVATE src/poly/cpu_iq_avxvnni_8row.cpp src/poly/cpu_nemo_avxvnni.cpp)
        target_compile_definitions(strata_poly_cpu_iq8 PUBLIC STRATA_POLY_HAVE_CPU_IQ8_VNNI=1)
        set_source_files_properties(src/poly/cpu_iq_avxvnni_8row.cpp src/poly/cpu_nemo_avxvnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavxvnni")
      endif()
      check_cxx_compiler_flag(-mavx512f STRATA_POLY_HAS_MAVX512F)
      check_cxx_compiler_flag(-mavx512dq STRATA_POLY_HAS_MAVX512DQ)
      check_cxx_compiler_flag(-mavx512bw STRATA_POLY_HAS_MAVX512BW)
      check_cxx_compiler_flag(-mavx512vl STRATA_POLY_HAS_MAVX512VL)
      check_cxx_compiler_flag(-mavx512vnni STRATA_POLY_HAS_MAVX512VNNI)
      check_cxx_compiler_flag(-mavx512vbmi STRATA_POLY_HAS_MAVX512VBMI)
      if(STRATA_POLY_HAS_MAVX512F AND STRATA_POLY_HAS_MAVX512DQ AND STRATA_POLY_HAS_MAVX512BW AND
         STRATA_POLY_HAS_MAVX512VL AND STRATA_POLY_HAS_MAVX512VNNI AND STRATA_POLY_HAS_MAVX512VBMI)
        target_sources(strata_poly_cpu_iq8 PRIVATE src/poly/cpu_iq_avx512vnni_8row.cpp
                                                   src/poly/cpu_iq3_fast_avx512.cpp)
        target_compile_definitions(strata_poly_cpu_iq8 PUBLIC STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI=1)
        set_source_files_properties(src/poly/cpu_iq_avx512vnni_8row.cpp src/poly/cpu_iq3_fast_avx512.cpp PROPERTIES COMPILE_OPTIONS
          "-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c")
      endif()
    endif()
    if(TARGET strata_poly_cpu_nvfp4_avx512)
      target_link_libraries(strata_poly_cpu_iq8 PUBLIC strata_poly_cpu_nvfp4_avx512)
    endif()
  else()
    add_library(strata_poly_cpu_iq8 INTERFACE)
    if(TARGET strata_poly_cpu_nvfp4_avx512)
      target_link_libraries(strata_poly_cpu_iq8 INTERFACE strata_poly_cpu_nvfp4_avx512)
    endif()
  endif()
  target_link_libraries(strata_poly_mmq PUBLIC strata_poly_cpu_iq8)

  if(STRATA_ENABLE_CUDA)
    # Opt-in Qwen4 CUDA SM80+ kernels (QSA v3 TC attention, GDN prompt, QSA select v2).
    # qwen4_qsa_tc.cu is gated to SM80+ (with 12x -> 12xa so Blackwell sm_120a uses native
    # cvt.rn.f16x2.e2m1x2 PTX while sm_80/sm_89 use the branchless __byte_perm path).
    if(_strata_poly_sm80_12xa_archs)
      add_library(strata_poly_qsa_tc_obj OBJECT src/poly/qwen4_qsa_tc.cu src/poly/qwen4_qsa_pair_f16pv.cu
                  src/poly/qwen4_qsa_pair_q8_f16pv.cu)
      set_target_properties(strata_poly_qsa_tc_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_12xa_archs}")
      target_include_directories(strata_poly_qsa_tc_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_qsa_tc_stub qwen4_qsa_tc STRATA_POLY_NO_SM80_CUDA 1 qwen4_qsa_tc.cu)
      _strata_poly_write_stub_cpp(_qsa_pair_f16pv_stub qwen4_qsa_pair_f16pv STRATA_POLY_NO_SM80_CUDA 1 qwen4_qsa_pair_f16pv.cu)
      _strata_poly_write_stub_cpp(_qsa_pair_q8_f16pv_stub qwen4_qsa_pair_q8_f16pv STRATA_POLY_NO_SM80_CUDA 1 qwen4_qsa_pair_q8_f16pv.cu)
      add_library(strata_poly_qsa_tc_obj OBJECT "${_qsa_tc_stub}" "${_qsa_pair_f16pv_stub}" "${_qsa_pair_q8_f16pv_stub}")
      target_include_directories(strata_poly_qsa_tc_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # Blackwell sm_120a native mxf4nvf4 2-term FP4 QK + FP16-PV paired NVFP4 QSA prompt attention.
    if(_strata_poly_sm120_archs)
      add_library(strata_poly_qsa_pair_f16pv_sm120_obj OBJECT src/poly/qwen4_qsa_pair_f16pv_sm120.cu)
      set_target_properties(strata_poly_qsa_pair_f16pv_sm120_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm120_archs}")
      target_include_directories(strata_poly_qsa_pair_f16pv_sm120_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                              ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                              ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_qsa_pair_f16pv_sm120_stub qwen4_qsa_pair_f16pv_sm120
                                  STRATA_POLY_NO_QSA_PAIR_F16PV_SM120 1 qwen4_qsa_pair_f16pv_sm120.cu)
      add_library(strata_poly_qsa_pair_f16pv_sm120_obj OBJECT "${_qsa_pair_f16pv_sm120_stub}")
      target_include_directories(strata_poly_qsa_pair_f16pv_sm120_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                              ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # Blackwell sm_120a native mxf4nvf4 2-term FP4 QK + FP16-acc PV prefill for Muse-Glimmer NVFP4-G16 D=128.
    if(_strata_poly_sm120_archs)
      add_library(strata_poly_muse_nvfp4_d128_sm120_obj OBJECT src/poly/muse_nvfp4_d128_sm120.cu)
      set_target_properties(strata_poly_muse_nvfp4_d128_sm120_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm120_archs}")
      target_include_directories(strata_poly_muse_nvfp4_d128_sm120_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                               ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                               ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_muse_nvfp4_d128_sm120_stub muse_nvfp4_d128_sm120
                                  STRATA_POLY_NO_MUSE_FATTN_MXF4QK_SM120 1 muse_nvfp4_d128_sm120.cu)
      add_library(strata_poly_muse_nvfp4_d128_sm120_obj OBJECT "${_muse_nvfp4_d128_sm120_stub}")
      target_include_directories(strata_poly_muse_nvfp4_d128_sm120_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                               ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # W2-B: hc_fp8.cu (sm >= 89) and moe_mxfp8.cu (convert_q8_0_gpu on sm >= 89, TC kernels on sm_120a).
    if(_strata_poly_sm89_12xa_archs)
      add_library(strata_poly_fp8_mxfp8_obj OBJECT src/poly/hc_fp8.cu src/poly/moe_mxfp8.cu)
      set_target_properties(strata_poly_fp8_mxfp8_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm89_12xa_archs}")
      target_include_directories(strata_poly_fp8_mxfp8_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                   ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_hc_fp8_stub hc_fp8 STRATA_POLY_NO_SM89_CUDA 1 hc_fp8.cu)
      _strata_poly_write_stub_cpp(_moe_mxfp8_stub moe_mxfp8 STRATA_POLY_NO_SM89_CUDA 1 moe_mxfp8.cu)
      add_library(strata_poly_fp8_mxfp8_obj OBJECT "${_hc_fp8_stub}" "${_moe_mxfp8_stub}")
      target_include_directories(strata_poly_fp8_mxfp8_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # Blackwell sm_120a dynamic NVFP4 prefill (device_supported() requires major >= 12).
    if(_strata_poly_sm120_archs)
      add_library(strata_poly_prefill_nvfp4_obj OBJECT src/poly/prefill_nvfp4_kernels.cu src/poly/prefill_nvfp4_gemm.cu)
      set_target_properties(strata_poly_prefill_nvfp4_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm120_archs}")
      target_include_directories(strata_poly_prefill_nvfp4_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                       ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                       ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_prefill_nvfp4_stub prefill_nvfp4_gemm STRATA_CUBLASLT_NVFP4 0 prefill_nvfp4_gemm.cu)
      add_library(strata_poly_prefill_nvfp4_obj OBJECT "${_prefill_nvfp4_stub}")
      target_include_directories(strata_poly_prefill_nvfp4_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                       ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # Opt-in Blackwell/Ampere+ Flash128 V2 prompt attention (SM80+ only; cc < 80 returns false).
    if(_strata_poly_sm80_12xa_archs)
      add_library(strata_poly_attn_flash128_v2_obj OBJECT src/poly/attn_flash128_v2.cu)
      set_target_properties(strata_poly_attn_flash128_v2_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_12xa_archs}")
      target_include_directories(strata_poly_attn_flash128_v2_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                          ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_attn_flash128_v2_stub attn_flash128_v2 STRATA_POLY_NO_SM80_CUDA 1 attn_flash128_v2.cu)
      add_library(strata_poly_attn_flash128_v2_obj OBJECT "${_attn_flash128_v2_stub}")
      target_include_directories(strata_poly_attn_flash128_v2_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # CUDA SM80+ Tensor-Core NVFP4-G16 D=128 G=16 attention & Cascade kernels (STRATA_CUDA_MUSE_NVFP4_D128=0|1).
    if(_strata_poly_sm80_12xa_archs)
      add_library(strata_poly_muse_nvfp4_d128_obj OBJECT src/poly/muse_nvfp4_d128.cu)
      set_target_properties(strata_poly_muse_nvfp4_d128_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_12xa_archs}")
      target_include_directories(strata_poly_muse_nvfp4_d128_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                         ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                         ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_muse_nvfp4_d128_stub muse_nvfp4_d128 STRATA_POLY_NO_SM80_CUDA 1 muse_nvfp4_d128.cu)
      add_library(strata_poly_muse_nvfp4_d128_obj OBJECT "${_muse_nvfp4_d128_stub}")
      target_include_directories(strata_poly_muse_nvfp4_d128_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                         ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # Persistent native ModelOpt QAT NVFP4 dense engine for Muse-Glimmer & wide NVFP4 DFlash-2 (Blackwell sm_120a/sm_121a).
    if(_strata_poly_sm120_archs)
      add_library(strata_poly_muse_nvfp4_dense_obj OBJECT src/poly/muse_nvfp4_dense.cu)
      set_target_properties(strata_poly_muse_nvfp4_dense_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm120_archs}")
      target_include_directories(strata_poly_muse_nvfp4_dense_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                          ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_muse_dense_stub muse_nvfp4_dense STRATA_MUSE_NVFP4_DENSE_ENABLED 0 muse_nvfp4_dense.cu)
      add_library(strata_poly_muse_nvfp4_dense_obj OBJECT "${_muse_dense_stub}")
      target_include_directories(strata_poly_muse_nvfp4_dense_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # Fused SM121 GB10 UMA L2-hot N-paired FFN & non-GEMM prefill kernels for Muse-Glimmer NVFP4.
    if(_strata_poly_sm120_archs)
      add_library(strata_poly_muse_prefill_fuse_obj OBJECT src/poly/muse_prefill_fuse.cu)
      set_target_properties(strata_poly_muse_prefill_fuse_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm120_archs}")
      target_include_directories(strata_poly_muse_prefill_fuse_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                           ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                           ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_muse_prefill_fuse_stub muse_prefill_fuse STRATA_MUSE_NVFP4_DENSE_ENABLED 0 muse_prefill_fuse.cu)
      add_library(strata_poly_muse_prefill_fuse_obj OBJECT "${_muse_prefill_fuse_stub}")
      target_include_directories(strata_poly_muse_prefill_fuse_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                           ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # 4-bit bit-plane LM head: runs on SM80+ (RTX 30/40/A100/RTX 50), disabled on sm_75.
    if(_strata_poly_sm80_archs)
      add_library(strata_poly_lm_head_sm80_obj OBJECT src/poly/qwen4_lm_head_sm120.cu)
      set_target_properties(strata_poly_lm_head_sm80_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_archs}")
      target_include_directories(strata_poly_lm_head_sm80_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                      ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_lm_head_sm80_stub qwen4_lm_head_sm120 STRATA_POLY_NO_LM_HEAD_SM80 1 qwen4_lm_head_sm120.cu)
      add_library(strata_poly_lm_head_sm80_obj OBJECT "${_lm_head_sm80_stub}")
      target_include_directories(strata_poly_lm_head_sm80_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # SM90+ TMA warp-specialized Dense INT8 prefill GEMM (ws_tma_i8_device_supported() requires major >= 9).
    if(_strata_poly_sm90_archs)
      add_library(strata_poly_ws_tma_i8_obj OBJECT src/poly/prefill_i8_ws_tma_sm120.cu)
      set_target_properties(strata_poly_ws_tma_i8_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm90_archs}")
      target_include_directories(strata_poly_ws_tma_i8_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                   ${_strata_gpu_include_directories})
    endif()
    # SM100+ L2-tiled Gated-Residual prefill (qwen4_gr_prefill_sm120.cu; strictly __CUDA_ARCH__ >= 1000 / major >= 10).
    if(_strata_poly_sm100_archs)
      add_library(strata_poly_gr_prefill_sm100_obj OBJECT src/poly/qwen4_gr_prefill_sm120.cu)
      set_target_properties(strata_poly_gr_prefill_sm100_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm100_archs}")
      target_include_directories(strata_poly_gr_prefill_sm100_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                          ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_gr_prefill_sm100_stub qwen4_gr_prefill_sm120 STRATA_POLY_NO_GR_PREFILL_SM100 1 qwen4_gr_prefill_sm120.cu)
      add_library(strata_poly_gr_prefill_sm100_obj OBJECT "${_gr_prefill_sm100_stub}")
      target_include_directories(strata_poly_gr_prefill_sm100_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # SM80+ CUDA-only kernel units (inline stubs in headers when STRATA_POLY_NO_SM80_CUDA=1).
    if(_strata_poly_sm80_archs)
      add_library(strata_poly_sm80_kernels_obj OBJECT src/poly/bf16_tc_decode.cu
                                                      src/poly/qwen4_gdn_mid_chain.cu)
      set_target_properties(strata_poly_sm80_kernels_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_archs}")
      target_include_directories(strata_poly_sm80_kernels_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                      ${_strata_gpu_include_directories})
      add_library(strata_poly_gr_planes_mma_obj OBJECT src/poly/qwen4_gr_planes_mma.cu)
      set_target_properties(strata_poly_gr_planes_mma_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_archs}")
      target_include_directories(strata_poly_gr_planes_mma_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                       ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                       ${_strata_gpu_include_directories})
    endif()
    # Full-arch CUDA SM75+ Q8_0 LM head TC kernel (4x m8n8k16 on sm_75, SM80+ MMA on Ampere+).
    add_library(strata_poly_q80_lm_head_tc_obj OBJECT src/poly/q80_lm_head_tc.cu)
    target_include_directories(strata_poly_q80_lm_head_tc_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                      ${_strata_gpu_include_directories})
    # Wide masked-MMA MMVQ (SM80+ only; pure-C++ no-op stub on pre-SM80 builds).
    if(_strata_poly_sm80_archs)
      add_library(strata_poly_wide_mmvq_obj OBJECT src/poly/wide_mmvq.cu src/poly/wide_mmvq_iq.cu)
      set_target_properties(strata_poly_wide_mmvq_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_archs}")
      target_include_directories(strata_poly_wide_mmvq_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                   ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_wide_mmvq_stub wide_mmvq STRATA_POLY_NO_SM80_CUDA 1 wide_mmvq.cu)
      add_library(strata_poly_wide_mmvq_obj OBJECT "${_wide_mmvq_stub}")
      target_include_directories(strata_poly_wide_mmvq_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # DFlash2 INT8 TC / NVFP4 drafter kernels (SM80+ for df2_b16_fast INT8 TC, SM120 for NVFP4).
    if(_strata_poly_sm80_archs)
      add_library(strata_poly_df2_nvfp4_obj OBJECT src/poly/dflash2_poly_nvfp4.cu)
      set_target_properties(strata_poly_df2_nvfp4_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_archs}")
      target_include_directories(strata_poly_df2_nvfp4_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                   ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_df2_nvfp4_stub dflash2_poly_nvfp4 STRATA_DF2_NV4_CUDA 0 dflash2_poly_nvfp4.cu)
      add_library(strata_poly_df2_nvfp4_obj OBJECT "${_df2_nvfp4_stub}")
      target_include_directories(strata_poly_df2_nvfp4_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    # SM80+ Qwen4 opt kernels (QSA v3 LDM scorer, GDN prompt, IQ3_S TC, K-quant TC).
    # qwen4_qsa_select.cu, qwen4_qsa_topk_v2.cu, and qsa_topk_split_cuda.cu stay full-arch (live sm_75 kernels).
    if(_strata_poly_sm80_archs)
      add_library(strata_poly_qwen4_opt_sm80_obj OBJECT src/poly/qwen4_qsa_score_v3_ldm.cu
                                                        src/poly/qwen4_gdn_prompt.cu
                                                        src/poly/moe_iq3s_tc.cu
                                                        src/poly/moe_kquant_tc.cu
                                                        src/poly/moe_q6k_q80_tc.cu)
      set_target_properties(strata_poly_qwen4_opt_sm80_obj PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_sm80_archs}")
      target_include_directories(strata_poly_qwen4_opt_sm80_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                        ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                        ${_strata_gpu_include_directories})
    else()
      _strata_poly_write_stub_cpp(_q4_qsa_score_v3_ldm_stub qwen4_qsa_score_v3_ldm STRATA_POLY_NO_SM80_CUDA 1 qwen4_qsa_score_v3_ldm.cu)
      _strata_poly_write_stub_cpp(_q4_gdn_prompt_stub qwen4_gdn_prompt STRATA_POLY_NO_SM80_CUDA 1 qwen4_gdn_prompt.cu)
      _strata_poly_write_stub_cpp(_moe_iq3s_tc_stub moe_iq3s_tc STRATA_POLY_NO_SM80_CUDA 1 moe_iq3s_tc.cu)
      _strata_poly_write_stub_cpp(_moe_kquant_tc_stub moe_kquant_tc STRATA_POLY_NO_SM80_CUDA 1 moe_kquant_tc.cu)
      _strata_poly_write_stub_cpp(_moe_q6k_q80_tc_stub moe_q6k_q80_tc STRATA_POLY_NO_SM80_CUDA 1 moe_q6k_q80_tc.cu)
      add_library(strata_poly_qwen4_opt_sm80_obj OBJECT "${_q4_qsa_score_v3_ldm_stub}"
                                                        "${_q4_gdn_prompt_stub}"
                                                        "${_moe_iq3s_tc_stub}"
                                                        "${_moe_kquant_tc_stub}"
                                                        "${_moe_q6k_q80_tc_stub}")
      target_include_directories(strata_poly_qwen4_opt_sm80_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                        ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    endif()
    add_library(strata_poly_qwen4_opt STATIC $<TARGET_OBJECTS:strata_poly_qsa_tc_obj>
                $<TARGET_OBJECTS:strata_poly_qsa_pair_f16pv_sm120_obj>
                $<TARGET_OBJECTS:strata_poly_muse_nvfp4_d128_sm120_obj>
                $<TARGET_OBJECTS:strata_poly_qwen4_opt_sm80_obj>
                src/poly/qwen4_qsa_select.cu src/poly/qwen4_gr_inject_fuse.cu
                src/poly/qwen4_qsa_score_f16acc_ada.cu src/poly/qwen4_qsa_score_bf16_topk.cu
                src/poly/qwen4_qsa_topk_v2.cu src/poly/qsa_topk_split_cuda.cu
                src/poly/qwen4_rope_bf16_fast.cu src/poly/moe_iq2_tc.cu)
    if(TARGET strata_poly_gr_planes_mma_obj)
      target_sources(strata_poly_qwen4_opt PRIVATE $<TARGET_OBJECTS:strata_poly_gr_planes_mma_obj>)
    else()
      target_compile_definitions(strata_poly_qwen4_opt PUBLIC STRATA_POLY_NO_SM80_CUDA=1)
    endif()
    target_include_directories(strata_poly_qwen4_opt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${_strata_gpu_include_directories})
    target_link_libraries(strata_poly_qwen4_opt PUBLIC ${_strata_poly_upstream_lib} ${_strata_gpu_runtime_target})
    target_link_libraries(strata_poly_mmq PUBLIC strata_poly_qwen4_opt)
  elseif(STRATA_ENABLE_HIP)
    # AMD RDNA3 / RDNA3.5 / RDNA4 (gfx11 / gfx12) Wave32 WMMA QSA & GDN prompt kernels.
    set(_strata_hip_qwen4_opt_srcs src/poly/qwen4_qsa_hip.cu src/poly/qwen4_gdn_hip.cu)
    if(UNIX AND NOT APPLE)
      list(APPEND _strata_hip_qwen4_opt_srcs src/poly/npu_xdna_linear.cpp src/poly/npu_xdna_bridge.cu)
      set_source_files_properties(src/poly/npu_xdna_bridge.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_library(strata_poly_qwen4_opt STATIC ${_strata_hip_qwen4_opt_srcs})
    target_compile_definitions(strata_poly_qwen4_opt PRIVATE STRATA_POLY_HIP_F16_WMMA=1)
    target_include_directories(strata_poly_qwen4_opt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${_strata_gpu_include_directories})
    target_link_libraries(strata_poly_qwen4_opt PUBLIC ${_strata_poly_upstream_lib} ${_strata_gpu_runtime_target})
    if(UNIX AND NOT APPLE)
      target_link_libraries(strata_poly_qwen4_opt PUBLIC ${CMAKE_DL_LIBS})
      # Optional runtime-loaded AMD XDNA 2 (XRT) backend shared library (zero link dependency on strata-poly).
      set(STRATA_XRT_ROOT "" CACHE PATH "Optional XRT prefix containing include/xrt and lib/libxrt_coreutil.so")
      set(STRATA_UUID_INCLUDE_DIR "" CACHE PATH "Optional directory containing uuid/uuid.h for XRT plugin build")
      find_path(_strata_xrt_inc NAMES xrt/xrt_device.h HINTS "${STRATA_XRT_ROOT}/include" /opt/xilinx/xrt/include /usr/include)
      find_library(_strata_xrt_lib NAMES xrt_coreutil HINTS "${STRATA_XRT_ROOT}/lib/x86_64-linux-gnu" "${STRATA_XRT_ROOT}/lib" /opt/xilinx/xrt/lib /usr/lib/x86_64-linux-gnu)
      find_path(_strata_uuid_inc NAMES uuid/uuid.h HINTS "${STRATA_UUID_INCLUDE_DIR}" /usr/include)
      if(_strata_xrt_inc AND _strata_xrt_lib AND _strata_uuid_inc)
        add_library(strata_xdna_npu SHARED src/poly/npu_xdna_plugin.cpp)
        target_include_directories(strata_xdna_npu PRIVATE "${_strata_xrt_inc}" "${_strata_uuid_inc}")
        target_link_libraries(strata_xdna_npu PRIVATE "${_strata_xrt_lib}")
        get_filename_component(_strata_xrt_lib_dir "${_strata_xrt_lib}" DIRECTORY)
        set_target_properties(strata_xdna_npu PROPERTIES
          BUILD_RPATH "${_strata_xrt_lib_dir}"
          INSTALL_RPATH "${_strata_xrt_lib_dir}")
        message(STATUS "PolyStrata: building optional AMD XDNA 2 NPU plugin (strata_xdna_npu) with XRT at ${_strata_xrt_lib_dir}")
      endif()
    endif()
    target_link_libraries(strata_poly_mmq PUBLIC strata_poly_qwen4_opt)
  endif()

  # Dedicated Muse-Glimmer norm/attention/cascade CUDA+HIP kernels shared by strata_poly_kernels and standalone
  # kernels.cu tests so standalone test targets link without recompiling these units per executable.
  add_library(strata_poly_muse_kernels_obj OBJECT src/poly/muse_kernels_norm.cu src/poly/muse_kernels_attn.cu
                                                  src/poly/muse_kernels_cascade.cu)
  target_include_directories(strata_poly_muse_kernels_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                  ${_strata_gpu_include_directories})
  target_link_libraries(strata_poly_muse_kernels_obj PRIVATE ${_strata_gpu_runtime_target})
  # Shared Inkling 2 kernel shards (core, attention/flash/WMMA, DSpark/DFlash2 drafter) compiled once and reused
  # across strata_poly_kernels and standalone Inkling 2 GPU tests on both CUDA and HIP.
  add_library(strata_poly_inkling2_obj OBJECT src/poly/inkling2.cu src/poly/inkling2_attend.cu
                                              src/poly/inkling2_draft.cu)
  target_include_directories(strata_poly_inkling2_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                              ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                              ${_strata_gpu_include_directories})
  target_link_libraries(strata_poly_inkling2_obj PRIVATE ${_strata_gpu_runtime_target})
  if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
    # Splitting inkling2 into 3 shards drops each TU below nvcc's auto-compress fatbin threshold;
    # force cubin compression so binary/release archive size stays at or below the pre-split monolith.
    target_compile_options(strata_poly_inkling2_obj PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-all>)
  endif()
  set(STRATA_POLY_KERNELS_DEPS_OBJS $<TARGET_OBJECTS:strata_poly_muse_kernels_obj>)
  if(TARGET strata_poly_attn_flash128_v2_obj)
    list(APPEND STRATA_POLY_KERNELS_DEPS_OBJS $<TARGET_OBJECTS:strata_poly_attn_flash128_v2_obj>)
  endif()
  if(STRATA_ENABLE_CUDA)
    # Vectorized 16B float4 / ld.global.cv.v4.f32 + 1-fence CUDA doorbell fast path (sm120-8g-wddm-32g).
    add_library(strata_poly_bell_fast_obj OBJECT src/poly/bell_fast_cuda.cu)
    target_include_directories(strata_poly_bell_fast_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                 ${_strata_gpu_include_directories})
    target_link_libraries(strata_poly_bell_fast_obj PRIVATE ${_strata_gpu_runtime_target})
    list(APPEND STRATA_POLY_KERNELS_DEPS_OBJS $<TARGET_OBJECTS:strata_poly_bell_fast_obj>)

    # Graph-capturable hybrid CPU + GPU-PCIe parallel cold-expert split (partial-VRAM decode & batch).
    add_library(strata_poly_hybrid_cold_obj OBJECT src/poly/cuda_hybrid_cold_split.cu)
    target_include_directories(strata_poly_hybrid_cold_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                   ${_strata_gpu_include_directories})
    target_link_libraries(strata_poly_hybrid_cold_obj PRIVATE ${_strata_gpu_runtime_target})
    list(APPEND STRATA_POLY_KERNELS_DEPS_OBJS $<TARGET_OBJECTS:strata_poly_hybrid_cold_obj>)
  endif()

  set(STRATA_POLY_QWEN4_CU_SPLIT_SRCS
      src/poly/qwen4_head2.cu
      src/poly/qwen4_kv_nvfp4.cu
      src/poly/qwen4_gr_up_overlap_ada.cu)
  # Shared CUDA/HIP kernel static library for strata-poly and its full-engine tests:
  # avoids recompiling the heavy .cu units per binary and lets cuobjdump scan their
  # compiled stack usage once before engine.cpp compiles (STRATA_POLY_TRIM_STACK=1).
  add_library(strata_poly_kernels STATIC src/poly/basinkv.cu src/poly/qwen4.cu ${STRATA_POLY_QWEN4_CU_SPLIT_SRCS} src/poly/qwen4_qsa_idx_f16.cu
                                         src/poly/qwen4_qsa_shared_pfx.cu
                                         src/poly/qwen4_hostkv.cu src/poly/qwen4_batch_hostkv.cu
                                         src/poly/gpu_topk.cu src/poly/dense_tc.cu
                                         src/poly/dense_vmm_elastic.cpp
                                         src/poly/dense_q8_requant.cu $<TARGET_OBJECTS:strata_poly_inkling2_obj>
                                         src/poly/dflash2_poly.cu src/poly/dflash2_poly_batch_tc.cu
                                         src/poly/kernels.cu $<TARGET_OBJECTS:strata_poly_muse_kernels_obj>
                                         src/poly/kernels_dsv4.cu
                                         src/poly/nemochonk_kernels.cu)
  if(STRATA_ENABLE_CUDA)
    target_sources(strata_poly_kernels PRIVATE $<TARGET_OBJECTS:strata_poly_fp8_mxfp8_obj>
                                               $<TARGET_OBJECTS:strata_poly_prefill_nvfp4_obj>
                                               $<TARGET_OBJECTS:strata_poly_attn_flash128_v2_obj>
                                               $<TARGET_OBJECTS:strata_poly_bell_fast_obj>
                                               $<TARGET_OBJECTS:strata_poly_hybrid_cold_obj>
                                               $<TARGET_OBJECTS:strata_poly_muse_nvfp4_d128_obj>
                                               $<TARGET_OBJECTS:strata_poly_muse_nvfp4_dense_obj>
                                               $<TARGET_OBJECTS:strata_poly_muse_prefill_fuse_obj>
                                               $<TARGET_OBJECTS:strata_poly_lm_head_sm80_obj>
                                               $<TARGET_OBJECTS:strata_poly_gr_prefill_sm100_obj>
                                               $<TARGET_OBJECTS:strata_poly_q80_lm_head_tc_obj>
                                               $<TARGET_OBJECTS:strata_poly_wide_mmvq_obj>
                                               $<TARGET_OBJECTS:strata_poly_df2_nvfp4_obj>)
    if(TARGET strata_poly_ws_tma_i8_obj)
      target_sources(strata_poly_kernels PRIVATE $<TARGET_OBJECTS:strata_poly_ws_tma_i8_obj>)
    else()
      target_compile_definitions(strata_poly_kernels PUBLIC STRATA_POLY_NO_WS_TMA_I8=1)
    endif()
    if(TARGET strata_poly_sm80_kernels_obj)
      target_sources(strata_poly_kernels PRIVATE $<TARGET_OBJECTS:strata_poly_sm80_kernels_obj>)
    else()
      target_compile_definitions(strata_poly_kernels PUBLIC STRATA_POLY_NO_SM80_CUDA=1)
    endif()
  else()
    target_sources(strata_poly_kernels PRIVATE src/poly/qwen4_lm_head_sm120.cu
                                               src/poly/hc_fp8.cu src/poly/moe_mxfp8.cu
                                               src/poly/prefill_nvfp4_kernels.cu src/poly/prefill_nvfp4_gemm.cu
                                               src/poly/attn_flash128_v2.cu src/poly/muse_nvfp4_d128.cu
                                               src/poly/muse_nvfp4_dense.cu src/poly/muse_prefill_fuse.cu
                                               src/poly/wide_mmvq.cu src/poly/wide_mmvq_iq.cu
                                               src/poly/dflash2_poly_nvfp4.cu)
  endif()
  target_include_directories(strata_poly_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${_strata_gpu_include_directories})
  target_link_libraries(strata_poly_kernels PUBLIC ${_strata_poly_upstream_lib} strata_quant poly_cold_lut_cache
                                                   ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  if(STRATA_ENABLE_CUDA)
    target_link_libraries(strata_poly_kernels PUBLIC CUDA::cuda_driver)
  endif()
  if(TARGET strata_poly_qwen4_opt)
    target_link_libraries(strata_poly_kernels PUBLIC strata_poly_qwen4_opt)
  endif()
  if(TARGET strata_poly_mmq AND STRATA_ENABLE_HIP)
    target_link_libraries(strata_poly_kernels PUBLIC strata_poly_mmq)
  endif()

  set(_strata_poly_stack_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/poly/$<CONFIG>")
  set(_strata_poly_stack_header "${_strata_poly_stack_dir}/poly_stack_limit.hpp")
  set(_strata_poly_stack_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/poly_kernel_stack.cmake")
  set(_strata_poly_stack_enabled OFF)
  if(STRATA_ENABLE_CUDA)
    find_program(_strata_poly_cuobjdump NAMES cuobjdump HINTS "${CUDAToolkit_BIN_DIR}")
    set(_strata_poly_stack_libs strata_poly_kernels strata_poly_mmq strata_poly_moe_grouped strata_poly_qwen4_opt ${_strata_poly_upstream_lib})
    if(TARGET strata_gdn_mma)
      list(APPEND _strata_poly_stack_libs strata_gdn_mma)
    endif()
    set(_strata_poly_stack_inputs)
    foreach(_lib IN LISTS _strata_poly_stack_libs)
      list(APPEND _strata_poly_stack_inputs "$<TARGET_FILE:${_lib}>")
    endforeach()
    if(_strata_poly_cuobjdump)
      add_custom_command(OUTPUT "${_strata_poly_stack_header}"
        COMMAND "${CMAKE_COMMAND}" "-DCUOBJDUMP=${_strata_poly_cuobjdump}"
          "-DINPUTS=${_strata_poly_stack_inputs}" "-DOUTPUT=${_strata_poly_stack_header}"
          -P "${_strata_poly_stack_script}"
        DEPENDS ${_strata_poly_stack_libs} "${_strata_poly_stack_script}" "${_strata_poly_cuobjdump}"
        COMMENT "Scanning strata-poly CUDA kernel stack sizes (cuobjdump --dump-resource-usage)"
        VERBATIM)
    else()
      add_custom_command(OUTPUT "${_strata_poly_stack_header}"
        COMMAND "${CMAKE_COMMAND}" "-DCUOBJDUMP=" "-DINPUTS=" "-DOUTPUT=${_strata_poly_stack_header}"
          -P "${_strata_poly_stack_script}"
        DEPENDS "${_strata_poly_stack_script}"
        COMMENT "Generating fallback strata-poly stack limit header (cuobjdump absent)"
        VERBATIM)
    endif()
    add_custom_target(strata_poly_stack_gen DEPENDS "${_strata_poly_stack_header}")
    add_library(strata_poly_stack_limit STATIC src/poly/poly_stack_limit_value.cpp)
    add_dependencies(strata_poly_stack_limit strata_poly_stack_gen)
    target_include_directories(strata_poly_stack_limit PRIVATE "${_strata_poly_stack_dir}" "${CMAKE_CURRENT_SOURCE_DIR}/src/poly")
    target_compile_definitions(strata_poly_stack_limit PRIVATE STRATA_POLY_HAS_STACK_LIMIT=1)
    set(_strata_poly_stack_enabled ON)
  endif()
  macro(_strata_poly_attach_stack _tgt)
    if(_strata_poly_stack_enabled)
      if(CMAKE_GENERATOR MATCHES "^Ninja")
        # Link the archive path directly on Ninja so CMake does not chain
        # cmake_object_order_depends_target_${_tgt} -> strata_poly_stack_gen
        # and stall compilation of all .cpp sources until cuobjdump finishes.
        target_link_libraries(${_tgt} PRIVATE $<TARGET_FILE:strata_poly_stack_limit>)
      else()
        target_link_libraries(${_tgt} PRIVATE strata_poly_stack_limit)
      endif()
      target_compile_definitions(${_tgt} PRIVATE STRATA_POLY_HAS_STACK_LIMIT=1)
    endif()
  endmacro()

  # Pin the host libstdc++ (#671).  When nvcc's host compiler differs from CMAKE_CXX_COMPILER, CMake's CUDA module
  # can put that compiler's lib dir on the link path, so -lstdc++ binds to a libstdc++ lacking the CXXABI symbols the
  # CMAKE_CXX_COMPILER objects reference; linking the CXX compiler's own libstdc++ by full path pins the right one.
  set(_strata_host_libstdcxx "")
  if(NOT WIN32 AND NOT APPLE AND
     (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang") AND
     NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    execute_process(
      COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.so
      OUTPUT_VARIABLE _strata_libstdcxx_so
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _strata_libstdcxx_rc)
    if(_strata_libstdcxx_rc EQUAL 0 AND EXISTS "${_strata_libstdcxx_so}")
      set(_strata_host_libstdcxx "${_strata_libstdcxx_so}")
    else()
      message(WARNING "Could not locate libstdc++ using ${CMAKE_CXX_COMPILER}; linking with the default resolution")
    endif()
  endif()
  if(_strata_host_libstdcxx)
    target_link_libraries(strata_poly_mmq PUBLIC "${_strata_host_libstdcxx}")
  endif()
  set(STRATA_POLY_ENGINE_SPLIT_SRCS
      src/poly/engine_kv_cow.cpp
      src/poly/engine_state_io.cpp
      src/poly/prefetch_expert_async.cpp
      src/poly/engine_dispatch_summary.cpp
      src/poly/engine_mirror_stage.cpp
      src/poly/engine_stage_plan.cpp
      src/poly/engine_vmm.cpp
      src/poly/engine_moe_prefill.cpp
      src/poly/spec/lend_lite.cpp
      src/poly/cuda_window_graph.cpp
      src/poly/engine_hip_graph.cpp
      src/poly/engine_muse_ops.cpp
      src/poly/muse_glimmer.cpp
      src/poly/muse_glimmer_state.cpp
      src/poly/muse_glimmer_exec.cpp
      src/poly/qwen35_compact.cpp)
  set(STRATA_POLY_QWEN4_SPLIT_SRCS
      src/poly/qwen4_state_io.cpp
      src/poly/qwen4_draft_head.cpp
      src/poly/qwen4_cuda_solo_decode.cpp
      src/poly/qwen4_hip_mtp_graph.cpp
      src/poly/qwen4_cuda_qsa_prefill.cpp
      src/poly/qwen4_cuda_bmtp_ro.cpp
      src/poly/qwen4_win_outer_ws_tma.cpp
      src/poly/qwen4_agg_bf16_r.cpp
      src/poly/qwen4_batch_tree16.cpp
      src/poly/qwen4_solo_tree16_presubmit.cpp
      src/poly/cuda_hk_flat_prefill.cpp
      src/poly/cuda_qwen4_preload.cpp
      src/poly/tree_leviathan.cpp
      src/poly/solo_tree16_leviathan.cpp
      src/poly/ple_dequant_simd.cpp)
  if(MSVC)
    set_source_files_properties(src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} PROPERTIES COMPILE_OPTIONS "/bigobj")
  endif()

  if(STRATA_ENABLE_CUDA AND TARGET strata_gdn_mma)
    target_compile_definitions(strata_poly_mmq PUBLIC STRATA_POLY_GDN_MMA=1)
    target_link_libraries(strata_poly_mmq PUBLIC strata_gdn_mma)
    target_compile_definitions(strata_poly_kernels PUBLIC STRATA_POLY_GDN_MMA=1)
    target_link_libraries(strata_poly_kernels PUBLIC strata_gdn_mma)

    add_executable(poly_gdn_mma_test src/poly/gdn_mma_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_gdn_mma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(poly_gdn_mma_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_gdn_mma_test COMMAND poly_gdn_mma_test)
    set_tests_properties(poly_gdn_mma_test PROPERTIES SKIP_RETURN_CODE 77)
    # the mapped step launches (gdn_head_map.hpp): the modulo's bits are the plain call's, the interleave is
    # the pairing llama.cpp's qwen3next graph gives, checked against double recurrences
    add_executable(poly_gdn_head_map_test src/poly/gdn_head_map_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_gdn_head_map_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(poly_gdn_head_map_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_gdn_head_map_test COMMAND poly_gdn_head_map_test)
    set_tests_properties(poly_gdn_head_map_test PROPERTIES SKIP_RETURN_CODE 77)
    # Optional model/state check; run by hand with an MTP GGUF and frozen prompt IDs.
    add_executable(poly_gdn_mma_state_test src/poly/gdn_mma_state_test.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/expert_card.cpp src/poly/glm5next.cpp src/poly/nemochonk.cpp
                   src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp src/poly/lfm2moe.cpp
                   src/poly/flint.cpp src/poly/kolibri1.cpp src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS} src/poly/inkling2.cpp src/poly/inkling2_pictures.cpp src/poly/cpu_experts.cpp
                   src/core/conversation_memory.cpp)
    target_include_directories(poly_gdn_mma_state_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(poly_gdn_mma_state_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_spec strata_quant
                         ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target} CUDA::cuda_driver Threads::Threads)
    _strata_poly_attach_stack(poly_gdn_mma_state_test)
  endif()

  add_executable(strata-poly src/poly/main.cpp src/poly/cli_options.cpp src/poly/main_cli_helpers.cpp src/poly/duplex_session.cpp src/poly/grammar.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/expert_card.cpp src/poly/glm5next.cpp src/poly/nemochonk.cpp src/poly/qwen35.cpp src/poly/qwen3next.cpp
                            src/poly/gemma4.cpp src/poly/deepseek4.cpp src/poly/lfm2moe.cpp src/poly/flint.cpp
                            src/poly/kolibri1.cpp src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS} src/poly/inkling2.cpp src/poly/inkling2_pictures.cpp src/poly/cpu_experts.cpp
                            src/poly/spill.cpp src/core/conversation_memory.cpp)
  target_include_directories(strata-poly PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  # the driver's virtual memory calls: the attention caches grow with the conversation; on HIP they are HIP's
  # memory management calls, which the HIP runtime itself provides (hip_compat/cuda.h)
  if(STRATA_ENABLE_HIP)
    set(_strata_poly_driver "")
  else()
    set(_strata_poly_driver CUDA::cuda_driver)
  endif()
  target_link_libraries(strata-poly PRIVATE strata_poly_kernels strata_poly_mmq strata_poly_xgrammar ${_strata_poly_upstream_lib} strata_spec strata_quant
                                           ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                           ${_strata_poly_driver}
                                           Threads::Threads)
  # #1509: libstrata_core.a (pinned.cu.o) references strata::kernels::cpu::expert_layout();
  # on Linux HIP/ld.lld link order requires strata_kernels_cpu after strata_core.
  if(TARGET strata_core AND TARGET strata_kernels_cpu)
    target_link_libraries(strata_core PUBLIC strata_kernels_cpu)
  endif()
  if(WIN32)
    target_link_libraries(strata-poly PRIVATE advapi32)
  endif()
  _strata_poly_attach_stack(strata-poly)
  if(UNIX AND NOT APPLE)
    # Relocatable package layout: resolve bundled runtime libraries beside strata-poly via $ORIGIN.
    set_target_properties(strata-poly PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN")
    target_link_options(strata-poly PRIVATE -Wl,--enable-new-dtags)
  endif()
  # needs the model file, so it is run by hand: poly_expert_parity MODEL.gguf
  add_executable(poly_expert_parity src/poly/expert_parity.cpp src/poly/cpu_experts.cpp src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_expert_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                       ${_strata_gpu_include_directories})
  target_link_libraries(poly_expert_parity PRIVATE strata_poly_mmq ${_strata_poly_upstream_lib} strata_quant
                                                  ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                  Threads::Threads)
  # a read with the draft block repeats bit for bit; needs the model file, so it is run by hand:
  # poly_draft_race_test MODEL.gguf [RUNS] [LAYER_SPLIT]
  add_executable(poly_draft_race_test src/poly/draft_race_test.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/expert_card.cpp src/poly/glm5next.cpp src/poly/nemochonk.cpp
                                      src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                                      src/poly/lfm2moe.cpp src/poly/flint.cpp src/poly/kolibri1.cpp src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS} src/poly/inkling2.cpp src/poly/inkling2_pictures.cpp
                                      src/poly/cpu_experts.cpp
                                      src/core/conversation_memory.cpp)
  target_include_directories(poly_draft_race_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${_strata_gpu_include_directories})
  target_link_libraries(poly_draft_race_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_spec strata_quant
                                                    ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                    ${_strata_poly_driver} Threads::Threads)
  _strata_poly_attach_stack(poly_draft_race_test)
  # a layer split's greedy tokens, picked on the card and from the logits, against one card's; needs the model file,
  # so it is run by hand: poly_layer_split_picks_test MODEL.gguf [LAYER_SPLIT] [TOKENS]
  add_executable(poly_layer_split_picks_test src/poly/layer_split_picks_test.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/expert_card.cpp src/poly/glm5next.cpp src/poly/nemochonk.cpp
                                             src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                                             src/poly/lfm2moe.cpp src/poly/flint.cpp src/poly/kolibri1.cpp src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS} src/poly/inkling2.cpp src/poly/inkling2_pictures.cpp
                                             src/poly/cpu_experts.cpp
                                             src/core/conversation_memory.cpp)
  target_include_directories(poly_layer_split_picks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                ${_strata_gpu_include_directories})
  target_link_libraries(poly_layer_split_picks_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_spec strata_quant
                                                           ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                           ${_strata_poly_driver} Threads::Threads)
  _strata_poly_attach_stack(poly_layer_split_picks_test)
  # the engine's logits for a list of tokens as raw floats, to compare two builds or settings; needs the model file,
  # so it is run by hand: poly_logits_dump MODEL.gguf --tokens ID,ID,... (its usage says the rest)
  add_executable(poly_logits_dump src/poly/logits_dump.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/expert_card.cpp src/poly/glm5next.cpp src/poly/nemochonk.cpp
                                  src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                                  src/poly/lfm2moe.cpp src/poly/flint.cpp src/poly/kolibri1.cpp src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS} src/poly/inkling2.cpp src/poly/inkling2_pictures.cpp
                                  src/poly/cpu_experts.cpp
                                  src/core/conversation_memory.cpp)
  target_include_directories(poly_logits_dump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                     ${_strata_gpu_include_directories})
  target_link_libraries(poly_logits_dump PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_spec strata_quant
                                                ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                ${_strata_poly_driver} Threads::Threads)
  _strata_poly_attach_stack(poly_logits_dump)
  # a prompt batch's routing on the card against the hosts' routing; needs a card, so it is run by hand
  add_executable(poly_route_test src/poly/route_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_route_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                    ${_strata_gpu_include_directories})
  target_link_libraries(poly_route_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)
    add_executable(poly_moe_router_sm120_test src/poly/moe_router_sm120_test.cu)
    target_include_directories(poly_moe_router_sm120_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                 ${_strata_gpu_include_directories})
    target_link_libraries(poly_moe_router_sm120_test PRIVATE strata_poly_cuda_hw_topo ${_strata_gpu_runtime_target})
    add_test(NAME poly_moe_router_sm120_test COMMAND poly_moe_router_sm120_test)
    set_tests_properties(poly_moe_router_sm120_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()
  # the doorbell between a running card and the host (bell_ring(), bell_add()); needs a card (77 without one)
  add_executable(poly_bell_test src/poly/bell_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_bell_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                   ${_strata_gpu_include_directories})
  target_link_libraries(poly_bell_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  add_test(NAME poly_bell_test COMMAND poly_bell_test)
  set_tests_properties(poly_bell_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  if(STRATA_ENABLE_CUDA)
    add_executable(poly_hybrid_cold_test src/poly/cuda_hybrid_cold_test.cu $<TARGET_OBJECTS:strata_poly_hybrid_cold_obj>)
    target_include_directories(poly_hybrid_cold_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                             ${_strata_gpu_include_directories})
    target_link_libraries(poly_hybrid_cold_test PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME poly_hybrid_cold_test COMMAND poly_hybrid_cold_test)
    set_tests_properties(poly_hybrid_cold_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # Expert Deferral: doorbell ping-pong deferral, disabled parity, window min_rank and Inkling 2 linear f_conv
  add_executable(poly_defer_test src/poly/defer_test.cu $<TARGET_OBJECTS:strata_poly_inkling2_obj> src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_defer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                    ${_strata_gpu_include_directories})
  target_link_libraries(poly_defer_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  add_test(NAME poly_defer_test COMMAND poly_defer_test)
  set_tests_properties(poly_defer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the fused residual sum, RMS norm and Q8_1 quantization against the three launches; needs a card, run by hand
  add_executable(poly_norm_q8_test src/poly/norm_q8_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_norm_q8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                      ${_strata_gpu_include_directories})
  target_link_libraries(poly_norm_q8_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                  ${_strata_gpu_runtime_target})
  # a prompt batch's products with few outputs against the same sums on the host; needs a card, run by hand
  add_executable(poly_gemm_small_test src/poly/gemm_small_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_gemm_small_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${_strata_gpu_include_directories})
  target_link_libraries(poly_gemm_small_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # Inkling 2's token attention (ink_attend()): output hashes of a battery of calls, and a long-context bench; needs a
  # card, run by hand
  add_executable(poly_inkling2_attend_test src/poly/inkling2_attend_test.cu $<TARGET_OBJECTS:strata_poly_inkling2_obj> src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_inkling2_attend_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                               ${_strata_gpu_include_directories})
  target_link_libraries(poly_inkling2_attend_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                          ${_strata_gpu_runtime_target})
  # Inkling 2's one-pass controller down kernel (STRATA_INK_FAST_CTRL=1) against the default one and float64; needs a
  # card, run by hand
  add_executable(poly_ctrl_fast_test src/poly/ctrl_fast_test.cu $<TARGET_OBJECTS:strata_poly_inkling2_obj> src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_ctrl_fast_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${_strata_gpu_include_directories})
  target_link_libraries(poly_ctrl_fast_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                    ${_strata_gpu_runtime_target})
  # attend()'s blocks of rows against its other kernels and itself; needs a card, so it is run by hand
  add_executable(poly_attend_test src/poly/attend_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_attend_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                     ${_strata_gpu_include_directories})
  target_link_libraries(poly_attend_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  if(STRATA_ENABLE_CUDA)
    # Opt-in SM80+ 2-stage cp.async head_dim=128 Q8_0 Flash-Decode v2 (STRATA_POLY_CUDA_FLASH_DEC128_Q8=1)
    add_executable(poly_flash_dec128_q8_test src/poly/flash_dec128_q8_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_flash_dec128_q8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                 ${_strata_gpu_include_directories})
    target_link_libraries(poly_flash_dec128_q8_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_flash_dec128_q8_test COMMAND poly_flash_dec128_q8_test)
    set_tests_properties(poly_flash_dec128_q8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # Inkling 2's flash attention (ink_attend_batch()) against float64 and the paths it stands in for; needs a card,
  # so it is run by hand (--bench: its speed against attend_batch())
  add_executable(poly_ink_flash_test src/poly/ink_flash_test.cu $<TARGET_OBJECTS:strata_poly_inkling2_obj> src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_ink_flash_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                        ${_strata_gpu_include_directories})
  target_link_libraries(poly_ink_flash_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # Inkling 2's Q8_0 attention caches (--kv q8_0): stores and readers against the host; needs a card, run by hand
  add_executable(poly_inkling2_kvq8_test src/poly/inkling2_kvq8_test.cu $<TARGET_OBJECTS:strata_poly_inkling2_obj> src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_inkling2_kvq8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${_strata_gpu_include_directories})
  target_link_libraries(poly_inkling2_kvq8_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                        ${_strata_gpu_runtime_target})
  # Inkling 2's Q4_0 attention caches (--kv q4_0): stores and readers against the host; needs a card, run by hand
  add_executable(poly_inkling2_kvq4_test src/poly/inkling2_kvq4_test.cu $<TARGET_OBJECTS:strata_poly_inkling2_obj> src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_inkling2_kvq4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${_strata_gpu_include_directories})
  target_link_libraries(poly_inkling2_kvq4_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                        ${_strata_gpu_runtime_target})
  # DeepSeek V4's hyper-connection read for a batch against the rows one at a time; needs a card, run by hand
  add_executable(poly_hc_test src/poly/hc_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_hc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(poly_hc_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # a streamed cache's attention (--kv-resident): pieces merged by their (max, sum) against one call; needs a card
  add_executable(poly_merge_attn_test src/poly/merge_attn_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_merge_attn_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${_strata_gpu_include_directories})
  target_link_libraries(poly_merge_attn_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  add_executable(poly_hip_value_split_test src/poly/hip_value_split_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_hip_value_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                            ${_strata_gpu_include_directories})
  target_link_libraries(poly_hip_value_split_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  add_test(NAME poly_hip_value_split_test COMMAND poly_hip_value_split_test)
  set_tests_properties(poly_hip_value_split_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
  # STRATA_HIP_SPLIT_ATTEND (heads of 256 over a q8_0 cache): against an FP64 reference and the old kernels, the position on the card, the
  # fallback and a graph replay; needs a card with 32-lane waves (77 = skipped)
  add_executable(poly_hip_split_attend_test src/poly/hip_split_attend_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_hip_split_attend_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                            ${_strata_gpu_include_directories})
  target_link_libraries(poly_hip_split_attend_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  add_test(NAME poly_hip_split_attend_test COMMAND poly_hip_split_attend_test)
  set_tests_properties(poly_hip_split_attend_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # ink_attend_batch() on RDNA4's matrix cores against an FP64 reference and ink_attend(), and in 2 calls bit for bit;
  # needs a gfx12 card (77 = skipped)
  if(STRATA_ENABLE_HIP)
    add_executable(poly_inkling2_wmma_test src/poly/inkling2_wmma_test.cu $<TARGET_OBJECTS:strata_poly_inkling2_obj> src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_inkling2_wmma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                              ${_strata_gpu_include_directories})
    target_link_libraries(poly_inkling2_wmma_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_inkling2_wmma_test COMMAND poly_inkling2_wmma_test)
    set_tests_properties(poly_inkling2_wmma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    # NemoChonk's RDNA4 WMMA prompt attention against the scalar path it replaces; needs a gfx12 card (77 = skipped)
    add_executable(poly_nemochonk_wmma_test src/poly/nemochonk_wmma_test.cu src/poly/nemochonk_kernels.cu)
    target_include_directories(poly_nemochonk_wmma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                 ${_strata_gpu_include_directories})
    target_link_libraries(poly_nemochonk_wmma_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                          ${_strata_gpu_runtime_target})
    add_test(NAME poly_nemochonk_wmma_test COMMAND poly_nemochonk_wmma_test)
    set_tests_properties(poly_nemochonk_wmma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    add_executable(poly_idx_select_test src/poly/idx_select_test.cu)
    target_include_directories(poly_idx_select_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${_strata_gpu_include_directories})
    target_link_libraries(poly_idx_select_test PRIVATE strata_poly_kernels ${_strata_gpu_blas_target}
                                                       ${_strata_gpu_runtime_target})
    add_test(NAME poly_idx_select_test COMMAND poly_idx_select_test)
    set_tests_properties(poly_idx_select_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  # attend_batch() against attend() with Flint's heads, sinks and window ring; needs a card
  add_executable(poly_sink_attend_test src/poly/sink_attend_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_sink_attend_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${_strata_gpu_include_directories})
  target_link_libraries(poly_sink_attend_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # STRATA_HIP_PREFILL_FP32 (attend_batch() on FP32 inputs over a q8_0 cache): against an FP64 reference and the default path, and the
  # fallbacks; needs a card (77 = skipped)
  add_executable(poly_hip_prefill_fp32_test src/poly/hip_prefill_fp32_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_hip_prefill_fp32_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                            ${_strata_gpu_include_directories})
  target_link_libraries(poly_hip_prefill_fp32_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  add_test(NAME poly_hip_prefill_fp32_test COMMAND poly_hip_prefill_fp32_test)
  set_tests_properties(poly_hip_prefill_fp32_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # fattn_q8() and fattn_f16() (llama.cpp's flash-attention kernel) against attend_batch(), and with `dec` fdec_q8()
  # against attend(); needs a card, run by hand
  if(STRATA_POLY_MMQ OR STRATA_ENABLE_CUDA)
    add_executable(poly_fattn_test src/poly/fattn_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_fattn_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                      ${_strata_gpu_include_directories})
    target_link_libraries(poly_fattn_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  endif()
  # STRATA_POLY_STAGED_TILES: the staged experts in size classes, each a launch of its own tile width, against one
  # launch, bit for bit; needs a card
  add_executable(poly_mmq_tiles_test src/poly/mmq_tiles_test.cu)
  target_include_directories(poly_mmq_tiles_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                        ${_strata_gpu_include_directories})
  target_link_libraries(poly_mmq_tiles_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  add_test(NAME poly_mmq_tiles_test COMMAND poly_mmq_tiles_test)
  set_tests_properties(poly_mmq_tiles_test PROPERTIES SKIP_RETURN_CODE 77)
  # the int8 product of a matrix whose rows end inside a stage (32-value blocks) against the same rows padded with
  # zero blocks, bit for bit; needs a card
  if(NOT STRATA_POLY_MMQ)
    add_executable(poly_mmq_k32_test src/poly/mmq_k32_test.cu)
    target_include_directories(poly_mmq_k32_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                        ${_strata_gpu_include_directories})
    target_link_libraries(poly_mmq_k32_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_mmq_k32_test COMMAND poly_mmq_k32_test)
    add_test(NAME poly_mmq_k32_test_turing_int8 COMMAND poly_mmq_k32_test --turing-int8)
    add_test(NAME poly_mmq_k32_test_w4a8 COMMAND poly_mmq_k32_test)
    set_tests_properties(poly_mmq_k32_test poly_mmq_k32_test_turing_int8 poly_mmq_k32_test_w4a8 PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(poly_mmq_k32_test_w4a8 PROPERTIES ENVIRONMENT "STRATA_PREFILL_NVFP4=w4a8")
    if(STRATA_ENABLE_CUDA)
      if(TARGET strata_poly_nvfp4_x2)
        add_executable(poly_nvfp4_x2_fast_test src/poly/nvfp4_x2_fast_test.cu)
        target_include_directories(poly_nvfp4_x2_fast_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                   ${_strata_gpu_include_directories})
        target_link_libraries(poly_nvfp4_x2_fast_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
        add_test(NAME poly_nvfp4_x2_fast_test COMMAND poly_nvfp4_x2_fast_test)
        set_tests_properties(poly_nvfp4_x2_fast_test PROPERTIES SKIP_RETURN_CODE 77)
      endif()

      if(TARGET strata_poly_moe_nvfp4_sm120)
        add_executable(poly_moe_nvfp4_sm120_test src/poly/moe_nvfp4_sm120_test.cu)
        target_include_directories(poly_moe_nvfp4_sm120_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                     ${_strata_gpu_include_directories})
        target_link_libraries(poly_moe_nvfp4_sm120_test PRIVATE strata_poly_kernels strata_poly_mmq
                                                                 ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                                 ${_strata_gpu_runtime_target})
        add_test(NAME poly_moe_nvfp4_sm120_test COMMAND poly_moe_nvfp4_sm120_test)
        set_tests_properties(poly_moe_nvfp4_sm120_test PROPERTIES SKIP_RETURN_CODE 77)
      endif()

      if(TARGET strata_poly_nvfp4_x2)
        add_executable(poly_nvfp4_swiglu_fuse_test src/poly/nvfp4_swiglu_fuse_test.cu)
        target_include_directories(poly_nvfp4_swiglu_fuse_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                       ${_strata_gpu_include_directories})
        target_link_libraries(poly_nvfp4_swiglu_fuse_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib}
                                                                  ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
        add_test(NAME poly_nvfp4_swiglu_fuse_test COMMAND poly_nvfp4_swiglu_fuse_test)
        set_tests_properties(poly_nvfp4_swiglu_fuse_test PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(poly_nvfp4_down_scatter_test src/poly/nvfp4_down_scatter_test.cu)
        target_include_directories(poly_nvfp4_down_scatter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                        ${_strata_gpu_include_directories})
        target_link_libraries(poly_nvfp4_down_scatter_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
        add_test(NAME poly_nvfp4_down_scatter_test COMMAND poly_nvfp4_down_scatter_test)
        set_tests_properties(poly_nvfp4_down_scatter_test PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(poly_nvfp4_x2_sm120_test src/poly/mmq_nvfp4_x2_sm120_test.cu)
        target_include_directories(poly_nvfp4_x2_sm120_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                   ${_strata_gpu_include_directories})
        target_link_libraries(poly_nvfp4_x2_sm120_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
        add_test(NAME poly_nvfp4_x2_sm120_test COMMAND poly_nvfp4_x2_sm120_test)
        set_tests_properties(poly_nvfp4_x2_sm120_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()

      add_executable(poly_nvfp4_ada_test src/poly/nvfp4_ada_test.cu)
      target_include_directories(poly_nvfp4_ada_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                             ${_strata_gpu_include_directories})
      target_link_libraries(poly_nvfp4_ada_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME poly_nvfp4_ada_test COMMAND poly_nvfp4_ada_test)
      set_tests_properties(poly_nvfp4_ada_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
  endif()
  # a prompt product of each path (the card's, and the BLAS path with STRATA_POLY_PROMPT_BLAS=1) against a double-precision
  # product of ggml's dequantized weights; needs a card
  if(TARGET ggml-base)
    add_executable(poly_mmq_paths_test src/poly/mmq_paths_test.cu)
    target_include_directories(poly_mmq_paths_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                          ${_strata_gpu_include_directories} ${_strata_ggml_root}/ggml/include)
    target_link_libraries(poly_mmq_paths_test PRIVATE strata_poly_mmq ggml-base ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_mmq_paths_test COMMAND poly_mmq_paths_test)
    add_test(NAME poly_mmq_paths_test_blas COMMAND poly_mmq_paths_test)
    add_test(NAME poly_mmq_paths_test_x2 COMMAND poly_mmq_paths_test)
    add_test(NAME poly_mmq_paths_test_turing_int8 COMMAND poly_mmq_paths_test --turing-int8)
    add_test(NAME poly_mmq_paths_test_w4a8 COMMAND poly_mmq_paths_test)
    set_tests_properties(poly_mmq_paths_test poly_mmq_paths_test_blas poly_mmq_paths_test_x2 poly_mmq_paths_test_turing_int8 poly_mmq_paths_test_w4a8
                         PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(poly_mmq_paths_test_blas PROPERTIES ENVIRONMENT "STRATA_POLY_PROMPT_BLAS=1")
    set_tests_properties(poly_mmq_paths_test_x2 PROPERTIES ENVIRONMENT "STRATA_PREFILL_NVFP4=w4a4x2")
    set_tests_properties(poly_mmq_paths_test_w4a8 PROPERTIES ENVIRONMENT "STRATA_PREFILL_NVFP4=w4a8")
  endif()
  # LFM2's short convolution against the same arithmetic on the host; needs a card, so it is run by hand
  add_executable(poly_shortconv_test src/poly/shortconv_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_shortconv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                        ${_strata_gpu_include_directories})
  target_link_libraries(poly_shortconv_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # DeepSeek V4's kernels against the same arithmetic on the host; needs a card, so it is run by hand
  add_executable(poly_dsv4_test src/poly/dsv4_test.cu src/poly/kernels_dsv4.cu)
  target_include_directories(poly_dsv4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                   ${_strata_gpu_include_directories})
  target_link_libraries(poly_dsv4_test PRIVATE ${_strata_gpu_runtime_target})
  # Inkling 2's kernels (inkling2.cu) against the same arithmetic on the host, and the fused launches against the
  # calls they stand for; needs a card (77 without one)
  add_executable(poly_inkling2_test src/poly/inkling2_test.cu $<TARGET_OBJECTS:strata_poly_inkling2_obj> src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_inkling2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                       ${_strata_gpu_include_directories})
  target_link_libraries(poly_inkling2_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                   ${_strata_gpu_runtime_target})
  add_test(NAME poly_inkling2_test COMMAND poly_inkling2_test)
  set_tests_properties(poly_inkling2_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # Qwen4's kernels (qwen4.cu) and GDN sigmoid variant against FP64 host references; needs a card (77 without one)
  add_executable(poly_qwen4_test src/poly/qwen4_test.cu src/poly/qwen4.cu ${STRATA_POLY_QWEN4_CU_SPLIT_SRCS}
                                 src/poly/qwen4_hostkv.cu src/poly/qwen4_batch_hostkv.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_qwen4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                     ${_strata_gpu_include_directories})
  target_link_libraries(poly_qwen4_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                ${_strata_gpu_runtime_target})
  if(TARGET strata_poly_qwen4_opt)
    target_link_libraries(poly_qwen4_test PRIVATE strata_poly_qwen4_opt)
  endif()
  if(TARGET strata_poly_sm80_kernels_obj)
    target_sources(poly_qwen4_test PRIVATE $<TARGET_OBJECTS:strata_poly_sm80_kernels_obj>)
  endif()
  if(TARGET strata_poly_q80_lm_head_tc_obj)
    target_sources(poly_qwen4_test PRIVATE $<TARGET_OBJECTS:strata_poly_q80_lm_head_tc_obj>)
  endif()
  add_test(NAME poly_qwen4_test COMMAND poly_qwen4_test)
  set_tests_properties(poly_qwen4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  if(STRATA_ENABLE_CUDA AND TARGET strata_poly_qwen4_opt)
    if(_strata_poly_sm80_archs)
      add_executable(poly_qsa_gdn_opt_test src/poly/qsa_gdn_opt_test.cu src/poly/qwen4.cu ${STRATA_POLY_QWEN4_CU_SPLIT_SRCS} src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
      target_include_directories(poly_qsa_gdn_opt_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                               ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                               ${_strata_gpu_include_directories})
      target_link_libraries(poly_qsa_gdn_opt_test PRIVATE strata_poly_mmq strata_poly_qwen4_opt ${_strata_poly_upstream_lib}
                                                          ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      if(TARGET strata_poly_sm80_kernels_obj)
        target_sources(poly_qsa_gdn_opt_test PRIVATE $<TARGET_OBJECTS:strata_poly_sm80_kernels_obj>)
      endif()
      if(TARGET strata_poly_q80_lm_head_tc_obj)
        target_sources(poly_qsa_gdn_opt_test PRIVATE $<TARGET_OBJECTS:strata_poly_q80_lm_head_tc_obj>)
      endif()
      add_test(NAME poly_qsa_gdn_opt_test COMMAND poly_qsa_gdn_opt_test)
      set_tests_properties(poly_qsa_gdn_opt_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
    # SM80+ BF16 QSA score matrix + vectorized uint32_t Top-K parity, 2-seg CoW, fail-closed, & capture-safety test
    if(_strata_poly_sm80_archs)
      add_executable(poly_qsa_score_bf16_topk_test src/poly/qsa_score_bf16_topk_test.cu)
      target_include_directories(poly_qsa_score_bf16_topk_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                       ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                       ${_strata_gpu_include_directories})
      target_link_libraries(poly_qsa_score_bf16_topk_test PRIVATE strata_poly_kernels strata_poly_qwen4_opt
                                                                  ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                                  ${_strata_gpu_runtime_target})
      add_test(NAME poly_qsa_score_bf16_topk_test COMMAND poly_qsa_score_bf16_topk_test)
      set_tests_properties(poly_qsa_score_bf16_topk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
    if(_strata_poly_sm80_12xa_archs)
      add_executable(poly_qsa_pair_nvfp4_test src/poly/qsa_pair_nvfp4_test.cu)
      target_include_directories(poly_qsa_pair_nvfp4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                  ${_strata_gpu_include_directories})
      target_link_libraries(poly_qsa_pair_nvfp4_test PRIVATE strata_poly_kernels strata_poly_qwen4_opt
                                                             ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                             ${_strata_gpu_runtime_target})
      add_test(NAME poly_qsa_pair_nvfp4_test COMMAND poly_qsa_pair_nvfp4_test)
      set_tests_properties(poly_qsa_pair_nvfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      add_executable(poly_qsa_pair_f16pv_test src/poly/qsa_pair_f16pv_test.cu)
      target_include_directories(poly_qsa_pair_f16pv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                  ${_strata_gpu_include_directories})
      target_link_libraries(poly_qsa_pair_f16pv_test PRIVATE strata_poly_kernels strata_poly_qwen4_opt
                                                             ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                             ${_strata_gpu_runtime_target})
      add_test(NAME poly_qsa_pair_f16pv_test COMMAND poly_qsa_pair_f16pv_test)
      set_tests_properties(poly_qsa_pair_f16pv_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      if(_strata_poly_sm120_archs)
        add_executable(poly_qsa_pair_f16pv_sm120_test src/poly/qsa_pair_f16pv_sm120_test.cu)
        target_include_directories(poly_qsa_pair_f16pv_sm120_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                          ${_strata_gpu_include_directories})
        target_link_libraries(poly_qsa_pair_f16pv_sm120_test PRIVATE strata_poly_kernels strata_poly_qwen4_opt
                                                                     ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                                     ${_strata_gpu_runtime_target})
        add_test(NAME poly_qsa_pair_f16pv_sm120_test COMMAND poly_qsa_pair_f16pv_sm120_test)
        set_tests_properties(poly_qsa_pair_f16pv_sm120_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()
      add_executable(poly_qsa_pair_q8_test src/poly/qsa_pair_q8_test.cu)
      target_include_directories(poly_qsa_pair_q8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                               ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                               ${_strata_gpu_include_directories})
      target_link_libraries(poly_qsa_pair_q8_test PRIVATE strata_poly_kernels strata_poly_qwen4_opt
                                                          ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                          ${_strata_gpu_runtime_target})
      add_test(NAME poly_qsa_pair_q8_test COMMAND poly_qsa_pair_q8_test)
      set_tests_properties(poly_qsa_pair_q8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      add_executable(poly_qsa_pair_q8_f16pv_test src/poly/qsa_pair_q8_f16pv_test.cu)
      target_include_directories(poly_qsa_pair_q8_f16pv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                     ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                     ${_strata_gpu_include_directories})
      target_link_libraries(poly_qsa_pair_q8_f16pv_test PRIVATE strata_poly_kernels strata_poly_qwen4_opt
                                                                ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                                ${_strata_gpu_runtime_target})
      add_test(NAME poly_qsa_pair_q8_f16pv_test COMMAND poly_qsa_pair_q8_f16pv_test)
      set_tests_properties(poly_qsa_pair_q8_f16pv_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      add_executable(poly_gr_up_overlap_ada_test src/poly/gr_up_overlap_ada_test.cu)
      target_include_directories(poly_gr_up_overlap_ada_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                     ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                     ${_strata_gpu_include_directories})
      target_link_libraries(poly_gr_up_overlap_ada_test PRIVATE strata_poly_kernels strata_poly_qwen4_opt
                                                                ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                                ${_strata_gpu_runtime_target})
      add_test(NAME poly_gr_up_overlap_ada_test COMMAND poly_gr_up_overlap_ada_test)
      set_tests_properties(poly_gr_up_overlap_ada_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
    # Opt-in single-launch 1024-thread 11-bit radix q4_qsa_topk_seg v2 (STRATA_POLY_QSA_TOPK_V2=1): parity, graph, --bench
    add_executable(poly_qsa_topk_v2_test src/poly/qsa_topk_v2_test.cu src/poly/qwen4.cu ${STRATA_POLY_QWEN4_CU_SPLIT_SRCS} src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_qsa_topk_v2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                             ${_strata_gpu_include_directories})
    target_link_libraries(poly_qsa_topk_v2_test PRIVATE strata_poly_qwen4_opt ${_strata_poly_upstream_lib}
                                                        ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    if(TARGET strata_poly_q80_lm_head_tc_obj)
      target_sources(poly_qsa_topk_v2_test PRIVATE $<TARGET_OBJECTS:strata_poly_q80_lm_head_tc_obj>)
    endif()
    add_test(NAME poly_qsa_topk_v2_test COMMAND poly_qsa_topk_v2_test)
    set_tests_properties(poly_qsa_topk_v2_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  elseif(STRATA_ENABLE_HIP AND TARGET strata_poly_qwen4_opt AND NOT STRATA_POLY_MMQ)
    add_executable(poly_qwen4_hip_wmma_test src/poly/qwen4_hip_wmma_test.cu src/poly/qwen4.cu ${STRATA_POLY_QWEN4_CU_SPLIT_SRCS} src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_qwen4_hip_wmma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                ${_strata_gpu_include_directories})
    target_link_libraries(poly_qwen4_hip_wmma_test PRIVATE strata_poly_mmq strata_poly_qwen4_opt ${_strata_poly_upstream_lib}
                                                           ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_qwen4_hip_wmma_test COMMAND poly_qwen4_hip_wmma_test)
    set_tests_properties(poly_qwen4_hip_wmma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # Opt-in native FP16 QSA indexer idx_pool storage & scoring (STRATA_POLY_IDX_POOL_FP16=1): parity, Recall@512, --bench
  add_executable(poly_qsa_idx_f16_test src/poly/qsa_idx_f16_test.cu src/poly/qwen4_qsa_idx_f16.cu src/poly/qwen4.cu ${STRATA_POLY_QWEN4_CU_SPLIT_SRCS} src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_qsa_idx_f16_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                           ${_strata_gpu_include_directories})
  target_link_libraries(poly_qsa_idx_f16_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                      ${_strata_gpu_runtime_target})
  if(TARGET strata_poly_qwen4_opt)
    target_link_libraries(poly_qsa_idx_f16_test PRIVATE strata_poly_qwen4_opt)
  endif()
  if(TARGET strata_poly_q80_lm_head_tc_obj)
    target_sources(poly_qsa_idx_f16_test PRIVATE $<TARGET_OBJECTS:strata_poly_q80_lm_head_tc_obj>)
  endif()
  add_test(NAME poly_qsa_idx_f16_test COMMAND poly_qsa_idx_f16_test)
  set_tests_properties(poly_qsa_idx_f16_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # Opt-in grouped shared-prefix QSA indexer scoring (STRATA_POLY_QSA_SHARED_PFX=1): parity, graph replay, --bench
  add_executable(poly_qsa_shared_pfx_test src/poly/qsa_shared_pfx_test.cu src/poly/qwen4_qsa_shared_pfx.cu src/poly/qwen4.cu ${STRATA_POLY_QWEN4_CU_SPLIT_SRCS} src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  target_include_directories(poly_qsa_shared_pfx_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                              ${_strata_gpu_include_directories})
  target_link_libraries(poly_qsa_shared_pfx_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                         ${_strata_gpu_runtime_target})
  if(TARGET strata_poly_qwen4_opt)
    target_link_libraries(poly_qsa_shared_pfx_test PRIVATE strata_poly_qwen4_opt)
  endif()
  if(TARGET strata_poly_q80_lm_head_tc_obj)
    target_sources(poly_qsa_shared_pfx_test PRIVATE $<TARGET_OBJECTS:strata_poly_q80_lm_head_tc_obj>)
  endif()
  add_test(NAME poly_qsa_shared_pfx_test COMMAND poly_qsa_shared_pfx_test)
  set_tests_properties(poly_qsa_shared_pfx_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # Native strata-poly DFlash2 drafter (dflash2_poly.cu): synthetic causal/non-causal CPU reference parity across
  # BF16/Q8_0/Q4_0, tap-layer bounds validation, graph vs non-graph parity, plus optional real-weight parity & bench.
  add_executable(poly_dflash2_test src/poly/dflash2_poly_test.cu src/poly/dflash2_poly.cu
                                   src/poly/dflash2_poly_batch_tc.cu
                                   src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
  if(STRATA_ENABLE_CUDA)
    target_sources(poly_dflash2_test PRIVATE $<TARGET_OBJECTS:strata_poly_df2_nvfp4_obj>
                                             $<TARGET_OBJECTS:strata_poly_wide_mmvq_obj>)
  else()
    target_sources(poly_dflash2_test PRIVATE src/poly/dflash2_poly_nvfp4.cu src/poly/wide_mmvq.cu
                                             src/poly/wide_mmvq_iq.cu)
  endif()
  if(TARGET strata_poly_muse_nvfp4_dense_obj)
    target_sources(poly_dflash2_test PRIVATE $<TARGET_OBJECTS:strata_poly_muse_nvfp4_dense_obj>
                                             $<TARGET_OBJECTS:strata_poly_muse_prefill_fuse_obj>
                                             src/poly/dense_vmm_elastic.cpp)
  else()
    target_sources(poly_dflash2_test PRIVATE src/poly/attn_flash128_v2.cu src/poly/muse_nvfp4_dense.cu
                                             src/poly/muse_prefill_fuse.cu src/poly/dense_vmm_elastic.cpp)
  endif()
  target_include_directories(poly_dflash2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                      ${_strata_gpu_include_directories})
  target_link_libraries(poly_dflash2_test PRIVATE ${_strata_poly_upstream_lib} strata_quant ${_strata_gpu_blas_target}
                                                  ${_strata_gpu_runtime_target} Threads::Threads)
  if(STRATA_ENABLE_CUDA)
    target_link_libraries(poly_dflash2_test PRIVATE CUDA::cuda_driver)
  endif()
  if(TARGET strata_poly_mmq AND STRATA_ENABLE_HIP)
    target_link_libraries(poly_dflash2_test PRIVATE strata_poly_mmq)
  endif()
  add_test(NAME poly_dflash2_test COMMAND poly_dflash2_test)
  set_tests_properties(poly_dflash2_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_executable(poly_batch_df2_buckets_test src/poly/batch_df2_buckets_test.cpp)
  add_test(NAME poly_batch_df2_buckets_test COMMAND poly_batch_df2_buckets_test)
  add_executable(poly_batch_df2_policy_test src/poly/batch_df2_policy_test.cpp)
  add_test(NAME poly_batch_df2_policy_test COMMAND poly_batch_df2_policy_test)
  add_executable(poly_read_card_moe_policy_test src/poly/read_card_moe_policy_test.cpp)
  add_test(NAME poly_read_card_moe_policy_test COMMAND poly_read_card_moe_policy_test)
  # the pool of the CPU experts, without a model
  add_executable(poly_workers_test src/poly/workers_test.cpp src/poly/cpu_experts.cpp)
  target_link_libraries(poly_workers_test PRIVATE strata_poly_cpu_iq8 strata_quant Threads::Threads)
  add_test(NAME poly_workers_test COMMAND poly_workers_test)
  # the four-row dot products the CPU experts take, bit for bit against the one-row ones, without a model
  add_executable(poly_cpu_x4_test src/poly/cpu_x4_test.cpp src/poly/cpu_experts.cpp)
  target_link_libraries(poly_cpu_x4_test PRIVATE strata_poly_cpu_iq8 strata_quant Threads::Threads)
  add_test(NAME poly_cpu_x4_test COMMAND poly_cpu_x4_test)
  add_test(NAME poly_cpu_x4_test_iq4xs_v2 COMMAND poly_cpu_x4_test)   # the opt-in IQ4_XS four-row kernel
  set_tests_properties(poly_cpu_x4_test_iq4xs_v2 PROPERTIES ENVIRONMENT "STRATA_QUANT_IQ4XS_X4_V2=1")
  # 8-token AVX2 / AVX-VNNI / AVX-512 VNNI+VBMI CPU expert dot kernels (default ON; STRATA_POLY_CPU_IQ8=0 disables)
  add_executable(poly_cpu_iq8_test src/poly/cpu_iq8_test.cpp src/poly/cpu_experts.cpp)
  target_link_libraries(poly_cpu_iq8_test PRIVATE strata_poly_cpu_iq8 strata_quant Threads::Threads)
  add_test(NAME poly_cpu_iq8_test COMMAND poly_cpu_iq8_test)
  set_tests_properties(poly_cpu_iq8_test PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME poly_cpu_iq8_test_avx2 COMMAND poly_cpu_iq8_test)
  set_tests_properties(poly_cpu_iq8_test_avx2 PROPERTIES ENVIRONMENT "STRATA_FORCE_ISA=avx2" SKIP_RETURN_CODE 77)
  # Poly-owned NemoChonk CPU x4, exact zero-skipping sparse-down, AVX2 sqrelu, and Win32/Linux hybrid topology test
  add_executable(poly_cpu_nemo_test src/poly/cpu_nemo_test.cpp src/poly/cpu_experts.cpp)
  target_link_libraries(poly_cpu_nemo_test PRIVATE strata_poly_cpu_iq8 strata_quant Threads::Threads)
  add_test(NAME poly_cpu_nemo_test COMMAND poly_cpu_nemo_test)
  # T-MAC CPU cold-expert microbenchmark (native cpu_experts vs Path A vs Path B across ISAs and thread counts)
  add_executable(tmac_bench tests/quant/tmac_bench.cpp src/poly/cpu_experts.cpp)
  target_include_directories(tmac_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(tmac_bench PRIVATE strata_poly_cpu_iq8 strata_quant Threads::Threads)
  # the card's MXFP4 product against ggml's dequantizer on random blocks, without a model; needs a card, run by hand
  if(TARGET ggml-base)
    add_executable(poly_mxfp4_test src/poly/mxfp4_test.cu)
    target_include_directories(poly_mxfp4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_ggml_root}/ggml/include
                                                      ${_strata_gpu_include_directories})
    target_link_libraries(poly_mxfp4_test PRIVATE ${_strata_poly_upstream_lib} ggml-base ${_strata_gpu_runtime_target})
  endif()
  # Inkling 2's cached IQ3_S / IQ3_XXS slots launches with MmvqSlots::lanes against the same launches without it and
  # native_mmvq(), bit for bit, on random blocks (no model); CUDA only, needs a card
  if(STRATA_ENABLE_CUDA)
    add_executable(poly_iq3_lanes_test src/poly/iq3_lanes_test.cu)
    target_include_directories(poly_iq3_lanes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(poly_iq3_lanes_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_runtime_target})
    add_test(NAME poly_iq3_lanes_test COMMAND poly_iq3_lanes_test)
    set_tests_properties(poly_iq3_lanes_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # a token's attention products in one launch (native_mmvq_mixed(), native_mmvq_many()) against native_mmvq() a
  # matrix, bit for bit, on random blocks (no model); needs a card.  On HIP the native_mmvq_many() cases alone
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    add_executable(poly_project_mixed_test src/poly/project_mixed_test.cu)
    target_include_directories(poly_project_mixed_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                              ${_strata_gpu_include_directories})
    target_link_libraries(poly_project_mixed_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_runtime_target})
    add_test(NAME poly_project_mixed_test COMMAND poly_project_mixed_test)
    set_tests_properties(poly_project_mixed_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # Inkling 2's cached IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ1_M slots launches with MmvqSlots::lanes against the same
  # launches without it and native_mmvq(), bit for bit, on random blocks (no model); CUDA only, needs a card
  if(STRATA_ENABLE_CUDA)
    add_executable(poly_iq_slot_lanes_test src/poly/iq_slot_lanes_test.cu)
    target_include_directories(poly_iq_slot_lanes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(poly_iq_slot_lanes_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_runtime_target})
    add_test(NAME poly_iq_slot_lanes_test COMMAND poly_iq_slot_lanes_test)
    set_tests_properties(poly_iq_slot_lanes_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(poly_draft_head_indexed_test src/poly/draft_head_indexed_test.cu)
    target_include_directories(poly_draft_head_indexed_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(poly_draft_head_indexed_test PRIVATE strata_poly_kernels)
    add_test(NAME poly_draft_head_indexed_test COMMAND poly_draft_head_indexed_test)
    set_tests_properties(poly_draft_head_indexed_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    if(STRATA_ENABLE_HIP OR _strata_poly_sm80_archs)
      # Opt-in 0-ULP 4-bit bit-plane LM head parity (Q8_0, Q4_K, Q5_K, Q6_K) + --bench mode
      add_executable(poly_qwen4_lm_head_sm120_test src/poly/qwen4_lm_head_sm120_test.cu
                                                   src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
      if(TARGET strata_poly_lm_head_sm80_obj)
        target_sources(poly_qwen4_lm_head_sm120_test PRIVATE $<TARGET_OBJECTS:strata_poly_lm_head_sm80_obj>)
      else()
        target_sources(poly_qwen4_lm_head_sm120_test PRIVATE src/poly/qwen4_lm_head_sm120.cu)
      endif()
      target_include_directories(poly_qwen4_lm_head_sm120_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                       ${_strata_gpu_include_directories})
      target_link_libraries(poly_qwen4_lm_head_sm120_test PRIVATE ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                                  ${_strata_gpu_runtime_target})
      add_test(NAME poly_qwen4_lm_head_sm120_test COMMAND poly_qwen4_lm_head_sm120_test)
      set_tests_properties(poly_qwen4_lm_head_sm120_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    # Opt-in CUDA GPU exact top-64 logits selection + Sampler lossless parity & --bench mode
    add_executable(poly_gpu_topk_test src/poly/gpu_topk_test.cu src/poly/gpu_topk.cu)
    target_include_directories(poly_gpu_topk_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                          ${_strata_gpu_include_directories})
    target_link_libraries(poly_gpu_topk_test PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME poly_gpu_topk_test COMMAND poly_gpu_topk_test)
    set_tests_properties(poly_gpu_topk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # Poly-owned 2-launch fused MoE grouped kernels (STRATA_POLY_MOE_FUSED=1) vs default moe_card sequence (no model)
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    add_executable(poly_moe_grouped_test src/poly/moe_grouped_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_moe_grouped_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(poly_moe_grouped_test PRIVATE strata_poly_moe_grouped ${_strata_poly_upstream_lib} ${_strata_gpu_blas_target}
                                                        ${_strata_gpu_runtime_target})
    add_test(NAME poly_moe_grouped_test COMMAND poly_moe_grouped_test)
    set_tests_properties(poly_moe_grouped_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  if(STRATA_ENABLE_CUDA AND _strata_poly_sm80_archs)
    add_executable(poly_moe_iq3s_tc_test src/poly/moe_iq3s_tc_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_moe_iq3s_tc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                             ${_strata_gpu_include_directories})
    target_link_libraries(poly_moe_iq3s_tc_test PRIVATE strata_poly_qwen4_opt ${_strata_poly_upstream_lib}
                                                        ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_moe_iq3s_tc_test COMMAND poly_moe_iq3s_tc_test)
    set_tests_properties(poly_moe_iq3s_tc_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(poly_moe_kquant_tc_test src/poly/moe_kquant_tc_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_moe_kquant_tc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                               ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                               ${_strata_gpu_include_directories})
    target_link_libraries(poly_moe_kquant_tc_test PRIVATE strata_poly_qwen4_opt ${_strata_poly_upstream_lib}
                                                          ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_moe_kquant_tc_test COMMAND poly_moe_kquant_tc_test)
    set_tests_properties(poly_moe_kquant_tc_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(poly_moe_iq2_tc_test src/poly/moe_iq2_tc_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_moe_iq2_tc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                            ${_strata_gpu_include_directories})
    target_link_libraries(poly_moe_iq2_tc_test PRIVATE strata_poly_qwen4_opt ${_strata_poly_upstream_lib} strata_quant
                                                       ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_moe_iq2_tc_test COMMAND poly_moe_iq2_tc_test)
    set_tests_properties(poly_moe_iq2_tc_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(poly_moe_q6k_q80_tc_test src/poly/moe_q6k_q80_tc_test.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_moe_q6k_q80_tc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                ${_strata_gpu_include_directories})
    target_link_libraries(poly_moe_q6k_q80_tc_test PRIVATE strata_poly_qwen4_opt ${_strata_poly_upstream_lib}
                                                           ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_moe_q6k_q80_tc_test COMMAND poly_moe_q6k_q80_tc_test)
    set_tests_properties(poly_moe_q6k_q80_tc_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # the Q8_0 KV cache kernels (store_q8 / store_q8_at) against a host reference (GPU, synthetic, no model)
  if(STRATA_BUILD_TESTS)
    add_executable(poly_kv_q8_test src/poly/kv_q8_test.cpp src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_kv_q8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                       ${_strata_gpu_include_directories})
    target_link_libraries(poly_kv_q8_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                  Threads::Threads)
    add_test(NAME poly_kv_q8_test COMMAND poly_kv_q8_test)

    # BasinKV GPU suite: Quest INT8 outward rounding + scoring parity, SphereIndex INT4 WHT parity,
    # Radix Top-K + successor co-fetch + LRS eviction bijection, short-context bit-identicality,
    # INT8/WHT-INT4 UVA & non-UVA gather, CUDA graph replay across block boundaries, truncate & export/import.
    add_executable(poly_basinkv_test src/poly/basinkv_test.cu src/poly/basinkv.cpp src/poly/basinkv.cu src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_basinkv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${_strata_gpu_include_directories})
    target_link_libraries(poly_basinkv_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                    Threads::Threads)
    add_test(NAME poly_basinkv_test COMMAND poly_basinkv_test)
    set_tests_properties(poly_basinkv_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    if(STRATA_ENABLE_CUDA)
      # Paged shared BasinKV cold-block pool + CoW prefix sharing + CUDA Graph replay suite.
      add_executable(poly_basinkv_paged_test src/poly/basinkv_paged_test.cu src/poly/basinkv.cpp src/poly/basinkv.cu)
      target_include_directories(poly_basinkv_paged_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${_strata_gpu_include_directories})
      target_link_libraries(poly_basinkv_paged_test PRIVATE ${_strata_gpu_runtime_target} Threads::Threads)
      add_test(NAME poly_basinkv_paged_test COMMAND poly_basinkv_paged_test)
      set_tests_properties(poly_basinkv_paged_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    # End-to-end synthetic regression test for cross-TU ABI parity, Gemma 4 draft/no-draft (#448),
    # Inkling 2 batch/kv validation (#492/#439), and sentinel n_expert routing safety (#483/#418).
    add_executable(poly_regression_test src/poly/poly_regression_test.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/nemochonk.cpp
                                        src/poly/expert_card.cpp src/poly/glm5next.cpp
                                        src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                                        src/poly/lfm2moe.cpp src/poly/flint.cpp src/poly/kolibri1.cpp
                                        src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS} src/poly/inkling2.cpp
                                        src/poly/inkling2_pictures.cpp src/poly/cpu_experts.cpp
                                        src/core/conversation_memory.cpp)
    target_include_directories(poly_regression_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                            ${_strata_gpu_include_directories})
    target_link_libraries(poly_regression_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_spec strata_quant
                                                       ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                       ${_strata_poly_driver} Threads::Threads)
    _strata_poly_attach_stack(poly_regression_test)
    add_test(NAME poly_regression_test COMMAND poly_regression_test)
    set_tests_properties(poly_regression_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    # Unit tests for save_extra_only() and burst_needs_extra() across poly architectures.
    add_executable(poly_save_extra_only_test src/poly/save_extra_only_test.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/nemochonk.cpp
                                             src/poly/expert_card.cpp src/poly/glm5next.cpp
                                             src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                                             src/poly/lfm2moe.cpp src/poly/flint.cpp
                                             src/poly/kolibri1.cpp src/poly/laguna.cpp
                                             src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS} src/poly/inkling2.cpp src/poly/inkling2_pictures.cpp
                                             src/poly/cpu_experts.cpp src/core/conversation_memory.cpp)
    target_include_directories(poly_save_extra_only_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${_strata_gpu_include_directories})
    target_link_libraries(poly_save_extra_only_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib}
                                                            strata_spec strata_quant ${_strata_gpu_blas_target}
                                                            ${_strata_gpu_runtime_target} ${_strata_poly_driver}
                                                            Threads::Threads)
    _strata_poly_attach_stack(poly_save_extra_only_test)
    add_test(NAME poly_save_extra_only_test COMMAND poly_save_extra_only_test)
    set_tests_properties(poly_save_extra_only_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

    # End-to-end deterministic NemoChonk test: forward parity (all-GPU/all-CPU/mixed), L.moe_cache lifecycle,
    # batched MTP verify + rollback + draft_step, --kv q8_0 snapshot, BasinKV + batch>1, and idx_select SMEM.
    add_executable(poly_nemochonk_test src/poly/nemochonk_test.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp
                                       src/poly/nemochonk.cpp src/poly/expert_card.cpp src/poly/glm5next.cpp
                                       src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp
                                       src/poly/deepseek4.cpp src/poly/lfm2moe.cpp src/poly/flint.cpp
                                       src/poly/kolibri1.cpp src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS}
                                       src/poly/inkling2.cpp src/poly/inkling2_pictures.cpp src/poly/cpu_experts.cpp
                                       src/core/conversation_memory.cpp)
    target_include_directories(poly_nemochonk_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                           ${_strata_gpu_include_directories})
    target_link_libraries(poly_nemochonk_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib}
                                                      strata_spec strata_quant ${_strata_gpu_blas_target}
                                                      ${_strata_gpu_runtime_target} ${_strata_poly_driver}
                                                      Threads::Threads)
    _strata_poly_attach_stack(poly_nemochonk_test)
    add_test(NAME poly_nemochonk_test COMMAND poly_nemochonk_test)
    set_tests_properties(poly_nemochonk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    # GPU likeliest()/likeliest_rows() + Engine::picked() non-finite logits guardrail test.
    add_executable(poly_likeliest_guard_test src/poly/likeliest_guard_test.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/nemochonk.cpp
                                             src/poly/expert_card.cpp src/poly/glm5next.cpp
                                             src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                                             src/poly/lfm2moe.cpp src/poly/flint.cpp
                                             src/poly/kolibri1.cpp src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS}
                                             src/poly/inkling2.cpp src/poly/inkling2_pictures.cpp src/poly/cpu_experts.cpp
                                             src/core/conversation_memory.cpp)
    target_include_directories(poly_likeliest_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                 ${_strata_gpu_include_directories})
    target_link_libraries(poly_likeliest_guard_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_spec strata_quant
                                                            ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                            ${_strata_poly_driver} Threads::Threads)
    _strata_poly_attach_stack(poly_likeliest_guard_test)
    add_test(NAME poly_likeliest_guard_test COMMAND poly_likeliest_guard_test)
    set_tests_properties(poly_likeliest_guard_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

    # CUDA VMM hierarchical KV CoW prefix promotion, rollback, and revalidation unit test.
    add_executable(poly_cuda_kv_cow_promote_test src/poly/cuda_kv_cow_promote_test.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/nemochonk.cpp
                                                 src/poly/expert_card.cpp src/poly/glm5next.cpp
                                                 src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                                                 src/poly/lfm2moe.cpp src/poly/flint.cpp
                                                 src/poly/kolibri1.cpp src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS}
                                                 src/poly/inkling2.cpp src/poly/inkling2_pictures.cpp src/poly/cpu_experts.cpp
                                                 src/core/conversation_memory.cpp)
    target_include_directories(poly_cuda_kv_cow_promote_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                     ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                     ${_strata_gpu_include_directories})
    target_link_libraries(poly_cuda_kv_cow_promote_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_spec strata_quant
                                                                ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                                ${_strata_poly_driver} Threads::Threads)
    _strata_poly_attach_stack(poly_cuda_kv_cow_promote_test)
    add_test(NAME poly_cuda_kv_cow_promote_test COMMAND poly_cuda_kv_cow_promote_test)
    set_tests_properties(poly_cuda_kv_cow_promote_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

    # Split Muse-Glimmer-1.5-30B synthetic end-to-end & kernel unit test suite.
    # Shared OBJECT library compiles engine/model/common host TUs once across all split test executables.
    add_library(poly_muse_glimmer_test_host OBJECT
                src/poly/muse_glimmer_test_common.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS}
                src/poly/basinkv.cpp src/poly/nemochonk.cpp src/poly/expert_card.cpp src/poly/glm5next.cpp
                src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                src/poly/lfm2moe.cpp src/poly/flint.cpp src/poly/kolibri1.cpp src/poly/laguna.cpp
                src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS} src/poly/inkling2.cpp
                src/poly/inkling2_pictures.cpp src/poly/cpu_experts.cpp src/core/conversation_memory.cpp)
    target_include_directories(poly_muse_glimmer_test_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                   ${_strata_gpu_include_directories})
    target_link_libraries(poly_muse_glimmer_test_host PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib}
                                                              strata_spec strata_quant ${_strata_gpu_blas_target}
                                                              ${_strata_gpu_runtime_target} ${_strata_poly_driver}
                                                              Threads::Threads)
    set(_strata_poly_muse_tests
        poly_muse_glimmer_core_test:src/poly/muse_glimmer_core_test.cpp
        poly_muse_glimmer_nvfp4_kv_test:src/poly/muse_glimmer_nvfp4_kv_test.cpp
        poly_muse_glimmer_wavea_df2_test:src/poly/muse_glimmer_wavea_df2_test.cpp)
    if(STRATA_ENABLE_CUDA)
      list(APPEND _strata_poly_muse_tests
          poly_muse_glimmer_cuda_w1_test:src/poly/muse_glimmer_cuda_w1_test.cpp
          poly_muse_glimmer_nvfp4_prefill_test:src/poly/muse_glimmer_nvfp4_prefill_test.cpp
          poly_muse_glimmer_cow_test:src/poly/muse_glimmer_cow_test.cpp
          poly_muse_glimmer_cascade_test:src/poly/muse_glimmer_cascade_test.cpp
          poly_muse_glimmer_wave2_t12_test:src/poly/muse_glimmer_wave2_t12_test.cpp
          poly_muse_glimmer_nvfp4_dense_test:src/poly/muse_glimmer_nvfp4_dense_test.cpp)
    endif()
    foreach(_entry IN LISTS _strata_poly_muse_tests)
      string(REPLACE ":" ";" _pair "${_entry}")
      list(GET _pair 0 _tgt)
      list(GET _pair 1 _src)
      add_executable(${_tgt} ${_src} $<TARGET_OBJECTS:poly_muse_glimmer_test_host>)
      target_include_directories(${_tgt} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                 ${_strata_gpu_include_directories})
      target_link_libraries(${_tgt} PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib}
                                            strata_spec strata_quant ${_strata_gpu_blas_target}
                                            ${_strata_gpu_runtime_target} ${_strata_poly_driver}
                                            Threads::Threads)
      _strata_poly_attach_stack(${_tgt})
      add_test(NAME ${_tgt} COMMAND ${_tgt})
      set_tests_properties(${_tgt} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endforeach()
    if(STRATA_ENABLE_CUDA AND _strata_poly_sm120_archs)
      add_executable(poly_muse_prefill_fuse_test src/poly/muse_prefill_fuse_test.cu)
      target_include_directories(poly_muse_prefill_fuse_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                     ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                     ${_strata_gpu_include_directories})
      target_link_libraries(poly_muse_prefill_fuse_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                                ${_strata_gpu_blas_target}
                                                                ${_strata_gpu_runtime_target}
                                                                Threads::Threads)
      add_test(NAME poly_muse_prefill_fuse_test COMMAND poly_muse_prefill_fuse_test)
      set_tests_properties(poly_muse_prefill_fuse_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
  endif()
  # --kv int8/int8k's kernels (store_int8 / attend_int8) against ggml's own quantizer and against attend() over the
  # same numbers in fp16.  The reference is ggml-cpu's quantize_row_q8_0_ref, hence the ggml links; under HIP the
  # mma tier's probes are behind STRATA_USE_HIP (the dp4a tier is what runs there anyway).
  if(STRATA_BUILD_TESTS AND TARGET ggml-cpu)
    add_executable(poly_kv_int8_test src/poly/kv_int8_test.cpp src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    target_include_directories(poly_kv_int8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                      ${_strata_gpu_include_directories} ${_strata_ggml_root}/ggml/include)
    target_link_libraries(poly_kv_int8_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                  ggml-cpu ggml-base Threads::Threads)
    add_test(NAME poly_kv_int8_test COMMAND poly_kv_int8_test)
  endif()
  # W1-A DMTP
  target_sources(strata_poly_kernels PRIVATE src/poly/dmtp_poly.cu)
  target_link_libraries(strata_poly_kernels PUBLIC strata_poly_mmq)
  if(STRATA_BUILD_TESTS)
    add_executable(poly_dmtp_test src/poly/dmtp_poly_test.cu src/poly/dmtp_poly.cu src/poly/draft_head_screen.cu
                                  src/poly/kernels.cu ${STRATA_POLY_KERNELS_DEPS_OBJS})
    if(STRATA_ENABLE_CUDA)
      target_sources(poly_dmtp_test PRIVATE $<TARGET_OBJECTS:strata_poly_wide_mmvq_obj>)
    else()
      target_sources(poly_dmtp_test PRIVATE src/poly/wide_mmvq.cu src/poly/wide_mmvq_iq.cu)
    endif()
    target_include_directories(poly_dmtp_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                      ${_strata_gpu_include_directories})
    target_link_libraries(poly_dmtp_test PRIVATE strata_poly_mmq ${_strata_poly_upstream_lib} strata_spec strata_quant
                                                 ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                 Threads::Threads)
    add_test(NAME poly_dmtp_test COMMAND poly_dmtp_test)
    set_tests_properties(poly_dmtp_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()

  # W1-B SCREEN
  target_sources(strata_poly_kernels PRIVATE src/poly/draft_head_screen.cu)
  if(TARGET poly_dflash2_test)
    target_sources(poly_dflash2_test PRIVATE src/poly/draft_head_screen.cu)
  endif()
  if(STRATA_ENABLE_CUDA)
    set_source_files_properties(src/poly/draft_head_screen.cu PROPERTIES COMPILE_OPTIONS --use_fast_math)
  endif()
  if(STRATA_BUILD_TESTS)
    add_executable(draft_head_screen_test src/poly/draft_head_screen_test.cu src/poly/draft_head_screen.cu)
    target_include_directories(draft_head_screen_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                              ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                              ${_strata_gpu_include_directories})
    target_link_libraries(draft_head_screen_test PRIVATE ${_strata_poly_upstream_lib} strata_spec ${_strata_gpu_runtime_target}
                                                         Threads::Threads)
    add_test(NAME draft_head_screen_test COMMAND draft_head_screen_test)
    set_tests_properties(draft_head_screen_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()

  # W1-C PREFILL_Q8
  target_sources(strata_poly_kernels PRIVATE src/poly/prefill_q8_gemm.cu src/poly/prefill_q8_pipe_ada.cu)
  if(STRATA_ENABLE_CUDA)
    target_sources(strata_poly_kernels PRIVATE src/poly/prefill_q8_pipe_ada64.cu)
  endif()
  if(STRATA_ENABLE_CUDA AND (STRATA_BUILD_TESTS OR TARGET poly_dflash2_test))
    add_executable(prefill_q8_gemm_test src/poly/prefill_q8_gemm_test.cu)
    target_include_directories(prefill_q8_gemm_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                            ${_strata_gpu_include_directories})
    target_link_libraries(prefill_q8_gemm_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                       ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME prefill_q8_gemm_test COMMAND prefill_q8_gemm_test)
    set_tests_properties(prefill_q8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(poly_prefill_q8_pipe_ada_test src/poly/prefill_q8_pipe_ada_test.cu)
    target_include_directories(poly_prefill_q8_pipe_ada_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                     ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                     ${_strata_gpu_include_directories})
    target_link_libraries(poly_prefill_q8_pipe_ada_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                                ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_prefill_q8_pipe_ada_test COMMAND poly_prefill_q8_pipe_ada_test)
    set_tests_properties(poly_prefill_q8_pipe_ada_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(poly_prefill_q8_pipe_ada64_test src/poly/prefill_q8_pipe_ada64_test.cu)
    target_include_directories(poly_prefill_q8_pipe_ada64_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                       ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                       ${_strata_gpu_include_directories})
    target_link_libraries(poly_prefill_q8_pipe_ada64_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                                  ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_prefill_q8_pipe_ada64_test COMMAND poly_prefill_q8_pipe_ada64_test)
    set_tests_properties(poly_prefill_q8_pipe_ada64_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(poly_prefill_q8_fuse_test src/poly/prefill_q8_fuse_test.cu)
    target_include_directories(poly_prefill_q8_fuse_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                 ${_strata_gpu_include_directories})
    target_link_libraries(poly_prefill_q8_fuse_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                            ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_prefill_q8_fuse_test COMMAND poly_prefill_q8_fuse_test)
    set_tests_properties(poly_prefill_q8_fuse_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    if(TARGET strata_poly_ws_tma_i8_obj)
      add_executable(poly_prefill_i8_ws_tma_test src/poly/prefill_i8_ws_tma_test.cu)
      target_include_directories(poly_prefill_i8_ws_tma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                     ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                     ${_strata_gpu_include_directories})
      target_link_libraries(poly_prefill_i8_ws_tma_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                                 ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME poly_prefill_i8_ws_tma_test COMMAND poly_prefill_i8_ws_tma_test)
      set_tests_properties(poly_prefill_i8_ws_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    if(_strata_poly_sm100_archs)
      add_executable(poly_qwen4_gr_prefill_sm120_test src/poly/qwen4_gr_prefill_sm120_test.cu)
      target_include_directories(poly_qwen4_gr_prefill_sm120_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                          ${_strata_gpu_include_directories})
      target_link_libraries(poly_qwen4_gr_prefill_sm120_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                                     ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME poly_qwen4_gr_prefill_sm120_test COMMAND poly_qwen4_gr_prefill_sm120_test)
      set_tests_properties(poly_qwen4_gr_prefill_sm120_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    add_executable(prefill_q8_wide_tc_test src/poly/prefill_q8_wide_tc_test.cu)
    target_include_directories(prefill_q8_wide_tc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                               ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                               ${_strata_gpu_include_directories})
    target_link_libraries(prefill_q8_wide_tc_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                          ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME prefill_q8_wide_tc_test COMMAND prefill_q8_wide_tc_test)
    set_tests_properties(prefill_q8_wide_tc_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    if(TARGET strata_poly_gr_planes_mma_obj)
      # Opt-in CUDA SM80+ q8_planes INT8 TC GR (STRATA_POLY_CUDA_GR_PLANES_MMA=1) + vec4 gr_norm parity tests
      add_executable(qwen4_gr_planes_mma_test src/poly/qwen4_gr_planes_mma_test.cu)
      target_include_directories(qwen4_gr_planes_mma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                  ${_strata_gpu_include_directories})
      target_link_libraries(qwen4_gr_planes_mma_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                             ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME qwen4_gr_planes_mma_test COMMAND qwen4_gr_planes_mma_test)
      set_tests_properties(qwen4_gr_planes_mma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    if(TARGET strata_poly_sm80_kernels_obj)
      # Cross-gen CUDA SM80+/SM120 persistent 1-kernel GDN mid-chain parity, dynamic grid, and CUDA Graph replay test
      add_executable(poly_gdn_mid_chain_test src/poly/qwen4_gdn_mid_chain_test.cu)
      target_include_directories(poly_gdn_mid_chain_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                 ${_strata_gpu_include_directories})
      target_link_libraries(poly_gdn_mid_chain_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                            ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME poly_gdn_mid_chain_test COMMAND poly_gdn_mid_chain_test)
      set_tests_properties(poly_gdn_mid_chain_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    # Opt-in CUDA R=128/256 batch width & 1-pass wide Q8/GR/indirect-meta GPU parity + CUDA Graph test
    add_executable(poly_cuda_step_rmax_test src/poly/cuda_step_rmax_test.cu)
    target_include_directories(poly_cuda_step_rmax_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                ${_strata_gpu_include_directories})
    target_link_libraries(poly_cuda_step_rmax_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                           ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_cuda_step_rmax_test COMMAND poly_cuda_step_rmax_test)
    set_tests_properties(poly_cuda_step_rmax_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(dense_q8_requant_test src/poly/dense_q8_requant_test.cu)
    target_include_directories(dense_q8_requant_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                             ${_strata_gpu_include_directories})
    target_link_libraries(dense_q8_requant_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                        ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME dense_q8_requant_test COMMAND dense_q8_requant_test)
    set_tests_properties(dense_q8_requant_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    if(_strata_poly_sm89_12xa_archs)
      # W2-B: FP8 HC rows, wide masked-MMA MMVQ, and Blackwell sm_120a MXFP8 routed experts tests
      add_executable(hc_fp8_test src/poly/hc_fp8_test.cu)
      target_include_directories(hc_fp8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                     ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                     ${_strata_gpu_include_directories})
      target_link_libraries(hc_fp8_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib} strata_quant
                                                ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME hc_fp8_test COMMAND hc_fp8_test)
      set_tests_properties(hc_fp8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    if(_strata_poly_sm80_archs)
      add_executable(wide_mmvq_test src/poly/wide_mmvq_test.cu)
      target_include_directories(wide_mmvq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                        ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                        ${_strata_gpu_include_directories})
      target_link_libraries(wide_mmvq_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib} strata_quant
                                                   ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME wide_mmvq_test COMMAND wide_mmvq_test)
      set_tests_properties(wide_mmvq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

      add_executable(wide_mmvq_iq_test src/poly/wide_mmvq_iq_test.cu)
      target_include_directories(wide_mmvq_iq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                           ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                           ${_strata_gpu_include_directories})
      target_link_libraries(wide_mmvq_iq_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib} strata_quant
                                                      ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME wide_mmvq_iq_test COMMAND wide_mmvq_iq_test)
      set_tests_properties(wide_mmvq_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    add_executable(bf16_wide_gemv_test src/poly/bf16_wide_gemv_test.cu)
    target_include_directories(bf16_wide_gemv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                           ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                           ${_strata_gpu_include_directories})
    target_link_libraries(bf16_wide_gemv_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                      ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME bf16_wide_gemv_test COMMAND bf16_wide_gemv_test)
    set_tests_properties(bf16_wide_gemv_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    if(TARGET strata_poly_sm80_kernels_obj)
      add_executable(bf16_tc_decode_test src/poly/bf16_tc_decode_test.cu)
      target_include_directories(bf16_tc_decode_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                             ${_strata_gpu_include_directories})
      target_link_libraries(bf16_tc_decode_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                        ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME bf16_tc_decode_test COMMAND bf16_tc_decode_test)
      set_tests_properties(bf16_tc_decode_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    add_executable(poly_q80_lm_head_tc_test src/poly/q80_lm_head_tc_test.cu)
    target_include_directories(poly_q80_lm_head_tc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                ${_strata_gpu_include_directories})
    target_link_libraries(poly_q80_lm_head_tc_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                           ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_q80_lm_head_tc_test COMMAND poly_q80_lm_head_tc_test)
    set_tests_properties(poly_q80_lm_head_tc_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(poly_gdn_ro_wide_test src/poly/gdn_ro_wide_test.cu)
    target_include_directories(poly_gdn_ro_wide_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                             ${_strata_gpu_include_directories})
    target_link_libraries(poly_gdn_ro_wide_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                        ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_gdn_ro_wide_test COMMAND poly_gdn_ro_wide_test)
    set_tests_properties(poly_gdn_ro_wide_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    if(_strata_poly_sm89_12xa_archs)
      add_executable(moe_mxfp8_test src/poly/moe_mxfp8_test.cu)
      target_include_directories(moe_mxfp8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                        ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                        ${_strata_gpu_include_directories})
      target_link_libraries(moe_mxfp8_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_quant
                                                   ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME moe_mxfp8_test COMMAND moe_mxfp8_test)
      set_tests_properties(moe_mxfp8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    # Opt-in CUDA SM80+ graphed wide batched DFlash2 parity, dynamic VRAM & zero-recapture graph test
    add_executable(poly_dflash2_batch_wide_test src/poly/dflash2_batch_wide_test.cu)
    target_include_directories(poly_dflash2_batch_wide_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                    ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                    ${_strata_gpu_include_directories})
    target_link_libraries(poly_dflash2_batch_wide_test PRIVATE strata_poly_kernels ${_strata_poly_upstream_lib}
                                                               strata_quant ${_strata_gpu_blas_target}
                                                               ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME poly_dflash2_batch_wide_test COMMAND poly_dflash2_batch_wide_test)
    set_tests_properties(poly_dflash2_batch_wide_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

    # W2-C Deliverable 2: Layer-split elastic KV, startup per-card ceilings, split adaptive swaps, & pinned MTP bounce
    add_executable(split_elastic_test src/poly/split_elastic_test.cpp src/poly/engine.cpp ${STRATA_POLY_ENGINE_SPLIT_SRCS} src/poly/basinkv.cpp src/poly/nemochonk.cpp
                                      src/poly/expert_card.cpp src/poly/glm5next.cpp
                                      src/poly/qwen35.cpp src/poly/qwen3next.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                                      src/poly/lfm2moe.cpp src/poly/flint.cpp src/poly/kolibri1.cpp
                                      src/poly/laguna.cpp src/poly/qwen4.cpp ${STRATA_POLY_QWEN4_SPLIT_SRCS} src/poly/inkling2.cpp
                                      src/poly/inkling2_pictures.cpp src/poly/cpu_experts.cpp
                                      src/core/conversation_memory.cpp)
    target_include_directories(split_elastic_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${_strata_gpu_include_directories})
    target_link_libraries(split_elastic_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_spec
                                                     strata_quant ${_strata_gpu_blas_target}
                                                     ${_strata_gpu_runtime_target} ${_strata_poly_driver}
                                                     Threads::Threads)
    _strata_poly_attach_stack(split_elastic_test)
    add_test(NAME split_elastic_test COMMAND split_elastic_test)
    set_tests_properties(split_elastic_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND (STRATA_BUILD_TESTS OR TARGET poly_dflash2_test))
    # W2-C Deliverable 1: Multi-segment single-launch concurrent batch attention/KV/GDN parity & CUDA/HIP Graph test
    add_executable(multi_seg_batch_test src/poly/multi_seg_batch_test.cu)
    target_include_directories(multi_seg_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                            ${_strata_gpu_include_directories})
    target_link_libraries(multi_seg_batch_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_quant
                                                       ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME multi_seg_batch_test COMMAND multi_seg_batch_test)
    set_tests_properties(multi_seg_batch_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    # Batched multi-sequence shared host-KV store, translate, epoch invalidation & indirect graph parity test
    add_executable(poly_batch_hostkv_test src/poly/qwen4_batch_hostkv_test.cu)
    target_include_directories(poly_batch_hostkv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                              ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                              ${_strata_gpu_include_directories})
    target_link_libraries(poly_batch_hostkv_test PRIVATE strata_poly_kernels strata_poly_mmq ${_strata_poly_upstream_lib} strata_quant
                                                         ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_batch_hostkv_test COMMAND poly_batch_hostkv_test)
    set_tests_properties(poly_batch_hostkv_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
      # Target-silicon CUDA L1 parity: ephemeral shared flat-KV NVFP4 prefill (BYIELD + refill + non-zero prefix +
      # HkSlabPool async chunk-table ops) + FP16 idx_pool TC vs tiled scorer parity
      add_executable(poly_cuda_hk_flat_parity_test src/poly/cuda_hk_flat_parity_test.cu
                                                   src/poly/cuda_hk_flat_prefill.cpp)
      target_include_directories(poly_cuda_hk_flat_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                       ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                       ${_strata_gpu_include_directories})
      target_link_libraries(poly_cuda_hk_flat_parity_test PRIVATE strata_poly_kernels strata_poly_mmq
                                                                  ${_strata_poly_upstream_lib} strata_quant
                                                                  ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                                  Threads::Threads)
      add_test(NAME poly_cuda_hk_flat_parity_test COMMAND poly_cuda_hk_flat_parity_test)
      set_tests_properties(poly_cuda_hk_flat_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    # Opt-in CUDA/HIP Window-Outer 1x embed upload + 0-ULP GPU stream broadcast (STRATA_POLY_CUDA_AGG_EMBED_BCAST=1)
    add_executable(poly_cuda_agg_embed_bcast_test src/poly/cuda_agg_embed_bcast_test.cu)
    target_include_directories(poly_cuda_agg_embed_bcast_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                                      ${_strata_gpu_include_directories})
    target_link_libraries(poly_cuda_agg_embed_bcast_test PRIVATE strata_poly_kernels strata_poly_mmq
                                                                 ${_strata_poly_upstream_lib} strata_quant
                                                                 ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME poly_cuda_agg_embed_bcast_test COMMAND poly_cuda_agg_embed_bcast_test)
    set_tests_properties(poly_cuda_agg_embed_bcast_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
endif()
# W1-D WIN_DIRECT
add_library(strata_poly_win_direct STATIC src/poly/win_direct_io.cpp)
target_include_directories(strata_poly_win_direct PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
target_link_libraries(strata_poly_win_direct PRIVATE Threads::Threads)
if(TARGET strata_poly_kernels)
  target_link_libraries(strata_poly_kernels PUBLIC strata_poly_win_direct)
  add_library(strata_poly_cuda_hw_topo STATIC src/poly/cuda_hw_topo.cpp)
  target_include_directories(strata_poly_cuda_hw_topo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(strata_poly_cuda_hw_topo PRIVATE Threads::Threads)
  if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906 AND DEFINED _strata_gpu_runtime_target)
    target_include_directories(strata_poly_cuda_hw_topo PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(strata_poly_cuda_hw_topo PRIVATE ${_strata_gpu_runtime_target})
  else()
    target_compile_definitions(strata_poly_cuda_hw_topo PRIVATE STRATA_CUDA_HW_TOPO_NO_CUDA=1)
  endif()
  target_link_libraries(strata_poly_kernels PUBLIC strata_poly_cuda_hw_topo)
  if(TARGET strata_poly_moe_grouped)
    target_link_libraries(strata_poly_moe_grouped PUBLIC strata_poly_cuda_hw_topo)
  endif()
  if(TARGET strata_poly_mmq)
    target_link_libraries(strata_poly_mmq PUBLIC strata_poly_cuda_hw_topo)
  endif()
  if(TARGET strata_poly_qwen4_opt)
    target_link_libraries(strata_poly_qwen4_opt PUBLIC strata_poly_cuda_hw_topo)
  endif()
  foreach(_topo_t IN ITEMS draft_head_screen_test poly_dflash2_test poly_dmtp_test)
    if(TARGET ${_topo_t})
      target_link_libraries(${_topo_t} PRIVATE strata_poly_cuda_hw_topo)
    endif()
  endforeach()
endif()
if(STRATA_BUILD_TESTS OR TARGET poly_dflash2_test)
  add_executable(win_direct_io_test src/poly/win_direct_io_test.cpp)
  target_link_libraries(win_direct_io_test PRIVATE strata_poly_win_direct Threads::Threads)
  add_test(NAME win_direct_io_test COMMAND win_direct_io_test)
endif()

# W1-E DISK_STORE
if(TARGET strata-poly)
  target_sources(strata-poly PRIVATE src/poly/conversation_disk_store.cpp)
  target_compile_definitions(strata-poly PRIVATE STRATA_POLY_HAVE_DISK_STORE=1)
endif()
if(TARGET glm_conversations_test)
  target_sources(glm_conversations_test PRIVATE src/poly/conversation_disk_store.cpp)
  target_compile_definitions(glm_conversations_test PRIVATE STRATA_POLY_HAVE_DISK_STORE=1)
  target_link_libraries(glm_conversations_test PRIVATE Threads::Threads)
endif()
if(STRATA_BUILD_TESTS)
  add_executable(conversation_disk_store_test src/poly/conversation_disk_store_test.cpp
                                              src/poly/conversation_disk_store.cpp)
  target_link_libraries(conversation_disk_store_test PRIVATE Threads::Threads)
  add_test(NAME conversation_disk_store_test COMMAND conversation_disk_store_test)
  add_executable(poly_conversations_test src/poly/conversations_test.cpp src/poly/spill.cpp
                                         src/poly/conversation_disk_store.cpp)
  if(MSVC)
    target_compile_options(poly_conversations_test PRIVATE /bigobj)
  endif()
  target_compile_definitions(poly_conversations_test PRIVATE STRATA_POLY_HAVE_DISK_STORE=1)
  target_link_libraries(poly_conversations_test PRIVATE Threads::Threads)
  add_test(NAME poly_conversations_test COMMAND poly_conversations_test)
  add_executable(poly_ttrace_test src/poly/ttrace_test.cpp)
  target_include_directories(poly_ttrace_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  if(WIN32)
    target_link_libraries(poly_ttrace_test PRIVATE psapi)
  endif()
  add_test(NAME poly_ttrace_test COMMAND poly_ttrace_test)
  add_executable(poly_suffix_tree_test src/poly/suffix_tree_test.cpp)
  target_include_directories(poly_suffix_tree_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_suffix_tree_test COMMAND poly_suffix_tree_test)
  add_executable(poly_sycl_xe_caps_test src/poly/sycl_xe_caps_test.cpp)
  target_include_directories(poly_sycl_xe_caps_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/sycl/src/poly)
  add_test(NAME poly_sycl_xe_caps_test COMMAND poly_sycl_xe_caps_test)
  add_executable(poly_bulk_pin_mirror_test src/poly/bulk_pin_mirror_test.cpp)
  target_include_directories(poly_bulk_pin_mirror_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_bulk_pin_mirror_test COMMAND poly_bulk_pin_mirror_test)
  add_executable(poly_mirror_dma_coalesce_test src/poly/mirror_dma_coalesce_test.cpp)
  target_include_directories(poly_mirror_dma_coalesce_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_mirror_dma_coalesce_test COMMAND poly_mirror_dma_coalesce_test)
  add_executable(poly_cuda_moe_agg_test src/poly/cuda_moe_agg_test.cpp)
  target_include_directories(poly_cuda_moe_agg_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_cuda_moe_agg_test COMMAND poly_cuda_moe_agg_test)
  add_executable(poly_cuda_agg_defer_save_test src/poly/cuda_agg_defer_save_test.cpp)
  target_include_directories(poly_cuda_agg_defer_save_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_cuda_agg_defer_save_test COMMAND poly_cuda_agg_defer_save_test)
  add_executable(poly_cuda_agg_fuse_logits_policy_test src/poly/cuda_agg_fuse_logits_policy_test.cpp)
  target_include_directories(poly_cuda_agg_fuse_logits_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_cuda_agg_fuse_logits_policy_test COMMAND poly_cuda_agg_fuse_logits_policy_test)
  add_executable(poly_cuda_agg_route_scatter_test src/poly/cuda_agg_route_scatter_test.cpp)
  target_include_directories(poly_cuda_agg_route_scatter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_cuda_agg_route_scatter_test PRIVATE Threads::Threads)
  add_test(NAME poly_cuda_agg_route_scatter_test COMMAND poly_cuda_agg_route_scatter_test)
  add_executable(poly_nvfp4_down_scatter_policy_test src/poly/nvfp4_down_scatter_policy_test.cpp)
  target_include_directories(poly_nvfp4_down_scatter_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_nvfp4_down_scatter_policy_test COMMAND poly_nvfp4_down_scatter_policy_test)
  add_executable(poly_cuda_elastic_evict_policy_test src/poly/cuda_elastic_evict_policy_test.cpp)
  target_include_directories(poly_cuda_elastic_evict_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_cuda_elastic_evict_policy_test COMMAND poly_cuda_elastic_evict_policy_test)
  add_executable(poly_dense_vmm_elastic_test src/poly/dense_vmm_elastic_test.cpp src/poly/dense_vmm_elastic.cpp)
  target_include_directories(poly_dense_vmm_elastic_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_compile_definitions(poly_dense_vmm_elastic_test PRIVATE STRATA_DENSE_VMM_HOST_ONLY=1)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_dense_vmm_elastic_test PRIVATE Threads::Threads)
  add_test(NAME poly_dense_vmm_elastic_test COMMAND poly_dense_vmm_elastic_test)
  if(TARGET strata_quant)
    find_package(Threads REQUIRED)
    add_executable(poly_cpu_nvfp4_avx512_test src/poly/cpu_nvfp4_avx512_test.cpp src/poly/cpu_experts.cpp)
    target_include_directories(poly_cpu_nvfp4_avx512_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    target_link_libraries(poly_cpu_nvfp4_avx512_test PRIVATE strata_poly_cpu_nvfp4_avx512 strata_quant Threads::Threads)
    if(TARGET strata_poly_cpu_iq8)
      target_link_libraries(poly_cpu_nvfp4_avx512_test PRIVATE strata_poly_cpu_iq8)
    endif()
    add_test(NAME poly_cpu_nvfp4_avx512_test COMMAND poly_cpu_nvfp4_avx512_test)
    add_test(NAME poly_cpu_nvfp4_avx512_test_avx2 COMMAND poly_cpu_nvfp4_avx512_test)
    set_tests_properties(poly_cpu_nvfp4_avx512_test_avx2 PROPERTIES ENVIRONMENT "STRATA_FORCE_ISA=avx2")
  endif()
  add_executable(poly_host_ram_reclaim_policy_test src/poly/host_ram_reclaim_policy_test.cpp)
  target_include_directories(poly_host_ram_reclaim_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_host_ram_reclaim_policy_test COMMAND poly_host_ram_reclaim_policy_test)
  add_executable(poly_cuda_cold_r1_policy_test src/poly/cuda_cold_r1_policy_test.cpp)
  target_include_directories(poly_cuda_cold_r1_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_cuda_cold_r1_policy_test PRIVATE Threads::Threads)
  if(TARGET strata_quant)
    target_sources(poly_cuda_cold_r1_policy_test PRIVATE src/poly/cpu_experts.cpp)
    target_include_directories(poly_cuda_cold_r1_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(poly_cuda_cold_r1_policy_test PRIVATE strata_poly_cpu_nvfp4_avx512 strata_quant)
    if(TARGET strata_poly_cpu_iq8)
      target_link_libraries(poly_cuda_cold_r1_policy_test PRIVATE strata_poly_cpu_iq8)
    endif()
    target_compile_definitions(poly_cuda_cold_r1_policy_test PRIVATE STRATA_POLY_TEST_WITH_ASIDE=1)
  endif()
  add_test(NAME poly_cuda_cold_r1_policy_test COMMAND poly_cuda_cold_r1_policy_test)
  add_executable(poly_cuda_vmm_inplace_resize_test src/poly/cuda_vmm_inplace_resize_test.cpp)
  target_include_directories(poly_cuda_vmm_inplace_resize_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_cuda_vmm_inplace_resize_test COMMAND poly_cuda_vmm_inplace_resize_test)
  add_executable(poly_settled_mmq_policy_test src/poly/settled_mmq_policy_test.cpp)
  target_include_directories(poly_settled_mmq_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_settled_mmq_policy_test COMMAND poly_settled_mmq_policy_test)
  add_executable(poly_serve_logprobs_test src/poly/serve_logprobs_test.cpp)
  target_include_directories(poly_serve_logprobs_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  add_test(NAME poly_serve_logprobs_test COMMAND poly_serve_logprobs_test)
endif()

# Opt-in multi-arch compiler parallelism & Ninja GPU compile job pool (all default 0 / disabled).
set(_strata_poly_gpu_targets
  strata_poly_kernels
  strata_poly_mmq
  strata_poly_mmq_mxfp4
  strata_poly_nvfp4_x2
  strata_poly_moe_nvfp4_sm120
  strata_poly_nvfp4_ada
  strata_poly_moe_grouped
  strata_poly_moe_grouped_tc_obj
  strata_poly_qwen4_opt
  strata_poly_qwen4_opt_sm80_obj
  strata_poly_qsa_tc_obj
  strata_poly_qsa_pair_f16pv_sm120_obj
  strata_poly_muse_nvfp4_d128_sm120_obj
  strata_poly_fp8_mxfp8_obj
  strata_poly_muse_kernels_obj
  strata_poly_inkling2_obj
  strata_poly_prefill_nvfp4_obj
  strata_poly_attn_flash128_v2_obj
  strata_poly_bell_fast_obj
  strata_poly_hybrid_cold_obj
  strata_poly_muse_nvfp4_d128_obj
  strata_poly_muse_nvfp4_dense_obj
  strata_poly_muse_prefill_fuse_obj
  strata_poly_lm_head_sm80_obj
  strata_poly_ws_tma_i8_obj
  strata_poly_gr_prefill_sm100_obj
  strata_poly_sm80_kernels_obj
  strata_poly_q80_lm_head_tc_obj
  strata_poly_wide_mmvq_obj
  strata_poly_df2_nvfp4_obj
  strata_poly_gr_planes_mma_obj
  strata_gdn_mma
  strata_poly_upstream_min
  strata_poly_nvfp4_decode_sm120)
set(_strata_poly_use_nvcc_threads OFF)
if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906 AND STRATA_POLY_NVCC_THREADS GREATER 0)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 11.2)
    set(_strata_poly_use_nvcc_threads ON)
  else()
    message(WARNING "STRATA_POLY_NVCC_THREADS=${STRATA_POLY_NVCC_THREADS} requires nvcc 11.2+; ignoring for CUDA ${CMAKE_CUDA_COMPILER_VERSION}")
  endif()
endif()
set(_strata_poly_use_hip_jobs OFF)
if(STRATA_ENABLE_HIP AND STRATA_POLY_HIP_PARALLEL_JOBS GREATER 0)
  set(_strata_poly_use_hip_jobs ON)
endif()
set(_strata_poly_use_hip_compress OFF)
if(STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906 AND STRATA_POLY_HIP_OFFLOAD_COMPRESS)
  include(CheckCompilerFlag)
  check_compiler_flag(HIP "--offload-compress" STRATA_POLY_HIP_HAS_OFFLOAD_COMPRESS)
  if(STRATA_POLY_HIP_HAS_OFFLOAD_COMPRESS)
    set(_strata_poly_use_hip_compress ON)
    message(STATUS "strata-poly: HIP --offload-compress enabled (STRATA_POLY_HIP_OFFLOAD_COMPRESS=ON)")
  else()
    message(STATUS "strata-poly: HIP compiler does not support --offload-compress; keeping uncompressed fatbin")
  endif()
endif()
set(_strata_poly_use_gpu_pool OFF)
if(STRATA_POLY_GPU_JOB_POOL GREATER 0 AND CMAKE_GENERATOR MATCHES "Ninja")
  set(_strata_poly_use_gpu_pool ON)
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS "strata_poly_gpu=${STRATA_POLY_GPU_JOB_POOL}")
endif()
foreach(_t IN LISTS _strata_poly_gpu_targets)
  if(NOT TARGET ${_t})
    continue()
  endif()
  if(_strata_poly_use_nvcc_threads)
    target_compile_options(${_t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--threads=${STRATA_POLY_NVCC_THREADS}>)
  endif()
  if(_strata_poly_use_hip_jobs)
    target_compile_options(${_t} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-parallel-jobs=${STRATA_POLY_HIP_PARALLEL_JOBS}>)
  endif()
  if(_strata_poly_use_hip_compress)
    target_compile_options(${_t} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:--offload-compress>)
  endif()
  if(_strata_poly_use_gpu_pool)
    set_target_properties(${_t} PROPERTIES JOB_POOL_COMPILE strata_poly_gpu)
  endif()
endforeach()
endmacro()
