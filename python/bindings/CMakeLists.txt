# python/bindings/CMakeLists.txt

cmake_minimum_required(VERSION 3.24)

# sources
set(PYBIND_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/_core_bindings.cpp)

# build the pybind11 module
pybind11_add_module(_cupdlpx_core MODULE ${PYBIND_SOURCES})

target_link_libraries(_cupdlpx_core PRIVATE 
    cupdlpx_core
)

get_target_property(CUPDLPX_PSLP_TYPE PSLP TYPE)

if(NOT WIN32)
  set(CUPDLPX_PYTHON_RPATH "")
  if(CUPDLPX_PSLP_TYPE STREQUAL "SHARED_LIBRARY")
    list(APPEND CUPDLPX_PYTHON_RPATH "$ORIGIN")
  endif()
  if(CUPDLPX_PYTHON_PIP_CUDA STREQUAL "13")
    list(APPEND CUPDLPX_PYTHON_RPATH "$ORIGIN/../nvidia/cu13/lib")
  elseif(CUPDLPX_PYTHON_PIP_CUDA STREQUAL "12")
    foreach(CUPDLPX_NVIDIA_LIB cuda_runtime cublas cusparse nvjitlink)
      list(APPEND CUPDLPX_PYTHON_RPATH "$ORIGIN/../nvidia/${CUPDLPX_NVIDIA_LIB}/lib")
    endforeach()
  elseif(NOT CUPDLPX_PYTHON_PIP_CUDA STREQUAL "")
    message(FATAL_ERROR "CUPDLPX_PYTHON_PIP_CUDA must be empty, 12 or 13, got '${CUPDLPX_PYTHON_PIP_CUDA}'.")
  endif()
  set_target_properties(_cupdlpx_core PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "${CUPDLPX_PYTHON_RPATH}"
  )
endif()

# better error messages from pybind11
target_compile_definitions(_cupdlpx_core PRIVATE PYBIND11_DETAILED_ERROR_MESSAGES=1)

set(CUPDLPX_CUSPARSE_VERSION 0)
if(NOT USE_HIP)
  foreach(CUPDLPX_CUDA_INCLUDE_DIR ${CUDAToolkit_INCLUDE_DIRS})
    if(EXISTS "${CUPDLPX_CUDA_INCLUDE_DIR}/cusparse.h")
      file(STRINGS "${CUPDLPX_CUDA_INCLUDE_DIR}/cusparse.h" CUPDLPX_CUSPARSE_DEFINES
        REGEX "^#define CUSPARSE_VER_(MAJOR|MINOR|PATCH) ")
      foreach(CUPDLPX_PART MAJOR MINOR PATCH)
        string(REGEX REPLACE ".*#define CUSPARSE_VER_${CUPDLPX_PART} ([0-9]+).*" "\\1"
          CUPDLPX_CUSPARSE_${CUPDLPX_PART} "${CUPDLPX_CUSPARSE_DEFINES}")
      endforeach()
      math(EXPR CUPDLPX_CUSPARSE_VERSION
        "${CUPDLPX_CUSPARSE_MAJOR} * 1000 + ${CUPDLPX_CUSPARSE_MINOR} * 100 + ${CUPDLPX_CUSPARSE_PATCH}")
      break()
    endif()
  endforeach()
endif()

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/_build_info.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/_build_info.py
  @ONLY
)

# install into the Python package directory
if(CUPDLPX_PSLP_TYPE STREQUAL "SHARED_LIBRARY")
  install(TARGETS PSLP
    DESTINATION ${CUPDLPX_PYTHON_PACKAGE_DIR}
    COMPONENT python
  )
endif()

install(TARGETS _cupdlpx_core
  DESTINATION ${CUPDLPX_PYTHON_PACKAGE_DIR}
  COMPONENT python
)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/_build_info.py
  DESTINATION ${CUPDLPX_PYTHON_PACKAGE_DIR}
  COMPONENT python
)

if(WIN32)
  # Copy runtime DLLs known to CMake, such as PSLP. CUDA's imported targets are
  # UNKNOWN libraries, so CUDA DLLs are provided by the user's toolkit/environment.
  install(FILES $<TARGET_RUNTIME_DLLS:_cupdlpx_core>
    DESTINATION ${CUPDLPX_PYTHON_PACKAGE_DIR}
    COMPONENT python
    OPTIONAL
  )
endif()
