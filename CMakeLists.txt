# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(torch_gaudirt VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TORCH_GAUDIRT_BUILD_DEVICE
       "Link against GaudiRT device libraries (libgaudirt_c/ops/core.so) for Gaudi2 execution" ON)

set(GAUDIRT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../GaudiRT" CACHE PATH
    "Path to GaudiRT v2.0 source tree (public headers only)")
set(GAUDIRT_BUILD_DIR "${GAUDIRT_SOURCE_DIR}/build" CACHE PATH
    "Path to built GaudiRT v2.0 directory containing libgaudirt_c/ops/core.so")

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

# Query installed PyTorch include/lib paths & ABI directly from Python3 (zero CUDA dependency).
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
    "import pathlib, torch; p = pathlib.Path(torch.__file__).parent; print(str(p / 'include')); print(str(p / 'include' / 'torch' / 'csrc' / 'api' / 'include')); print(str(p / 'lib')); print(1 if torch.compiled_with_cxx11_abi() else 0)"
  OUTPUT_VARIABLE _TORCH_INFO
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _TORCH_RC
)
if(NOT _TORCH_RC EQUAL 0)
  message(FATAL_ERROR "Failed to inspect PyTorch installation via ${Python3_EXECUTABLE}")
endif()
string(REPLACE "\n" ";" _TORCH_LIST "${_TORCH_INFO}")
list(GET _TORCH_LIST 0 TORCH_INC_DIR)
list(GET _TORCH_LIST 1 TORCH_API_INC_DIR)
list(GET _TORCH_LIST 2 TORCH_LIB_DIR)
list(GET _TORCH_LIST 3 TORCH_CXX11_ABI)

find_library(TORCH_LIB NAMES torch PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(TORCH_CPU_LIB NAMES torch_cpu PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(TORCH_PYTHON_LIB NAMES torch_python PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(C10_LIB NAMES c10 PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

enable_testing()

if(TORCH_GAUDIRT_BUILD_DEVICE)
  find_library(GAUDIRT_C_LIB NAMES gaudirt_c PATHS "${GAUDIRT_BUILD_DIR}" NO_DEFAULT_PATH REQUIRED)

  add_library(_C MODULE
    csrc/gaudi_runtime.cpp
    csrc/gaudi_aten_ops.cpp
    csrc/gaudi_custom_ops.cpp
    csrc/gaudi_codegen_bridge.cpp
    csrc/gaudi_comm.cpp
    csrc/gaudi_pybind.cpp
  )
  set_target_properties(_C PROPERTIES
    PREFIX ""
    OUTPUT_NAME "_C"
    BUILD_RPATH "${GAUDIRT_BUILD_DIR};${TORCH_LIB_DIR}"
    INSTALL_RPATH "${GAUDIRT_BUILD_DIR};${TORCH_LIB_DIR}"
  )
  target_compile_definitions(_C PRIVATE
    TORCH_GAUDIRT_WITH_DEVICE=1
    _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}
  )
  target_include_directories(_C PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${GAUDIRT_SOURCE_DIR}/include"
  )
  target_link_libraries(_C PRIVATE
    "${GAUDIRT_C_LIB}"
    "${TORCH_PYTHON_LIB}"
    "${TORCH_LIB}"
    "${TORCH_CPU_LIB}"
    "${C10_LIB}"
  )

  # Strict peer-frontend C11 ABI boundary guards:
  #   - ZERO Synapse, HCL, TPCFuser, ComplexGuid
  #   - ZERO FlashInferGaudi dependency (true sibling peer over libgaudirt_c.so!)
  #   - ZERO direct SCAL, hl-thunk, libgaudirt.so, or libgaudirt_ops.so DT_NEEDED linkage
  #   - Direct linkage ONLY to libgaudirt_c.so (+ libtorch)
  #   - ZERO imported C++ symbols from namespace gaudirt (`nm -u` closure)
  add_test(
    NAME test_00_ldd_peer_boundary
    COMMAND sh "${GAUDIRT_SOURCE_DIR}/tests/check_elf_deps.sh"
      $<TARGET_FILE:_C>
      --forbid-ldd "libSynapse|libhcl|libTPCFuser|libComplexGuid|libflashinfer_gaudi"
      --forbid-needed "libSynapse|libhcl|libTPCFuser|libComplexGuid|libflashinfer_gaudi|libscal|libhl-thunk|libgaudirt_ops\\.so|libgaudirt\\.so"
      --require-needed "libgaudirt_c\\.so"
  )
  add_test(
    NAME test_00_c_abi_symbol_closure
    COMMAND sh -c "! nm -u $<TARGET_FILE:_C> | grep -E '_ZN7gaudirt|gaudirt::'"
  )
else()
  # Pure-host build (zero Gaudi2 SDK / SCAL / hl-thunk): compiles Meta/FakeTensor custom ops
  # and the exact GaudiRT C11 MoE planner wrapper for CPU-only CI verification.
  add_library(_C MODULE
    csrc/gaudi_custom_ops.cpp
    csrc/gaudi_codegen_bridge.cpp
    csrc/gaudi_pybind.cpp
    "${GAUDIRT_SOURCE_DIR}/src/mme_desc.cpp"
    "${GAUDIRT_SOURCE_DIR}/src/ops/attention_plan.cpp"
    "${GAUDIRT_SOURCE_DIR}/src/ops/moe_plan.cpp"
    "${GAUDIRT_SOURCE_DIR}/src/c_api/gaudirt_moe_plan_c.cpp"
  )
  set_target_properties(_C PROPERTIES
    PREFIX ""
    OUTPUT_NAME "_C"
    BUILD_RPATH "${TORCH_LIB_DIR}"
    INSTALL_RPATH "${TORCH_LIB_DIR}"
  )
  target_compile_definitions(_C PRIVATE
    TORCH_GAUDIRT_WITH_DEVICE=0
    GAUDIRT_HOST_ONLY_C_PLANNER=1
    _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}
  )
  target_include_directories(_C PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${GAUDIRT_SOURCE_DIR}/include"
    "${GAUDIRT_SOURCE_DIR}/src"
  )
  target_link_libraries(_C PRIVATE
    "${TORCH_PYTHON_LIB}"
    "${TORCH_LIB}"
    "${TORCH_CPU_LIB}"
    "${C10_LIB}"
  )
endif()

add_test(
  NAME test_00_pure_c_abi_sources
  COMMAND sh -c "! grep -rnE '(^|[^a-zA-Z0-9_])gaudirt::|#include[[:space:]]+\"gaudirt/(ops/|c_interop)' ${CMAKE_CURRENT_SOURCE_DIR}/csrc/"
)

target_include_directories(_C SYSTEM PRIVATE
  "${TORCH_INC_DIR}"
  "${TORCH_API_INC_DIR}"
  "${Python3_INCLUDE_DIRS}"
)
target_compile_options(_C PRIVATE -Wall -Wextra -Wno-unused-parameter)
