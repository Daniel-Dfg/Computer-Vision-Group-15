cmake_minimum_required(VERSION 3.19)
project(emvs LANGUAGES CXX)

# ---- Compilation config ---- #

# C++ compiler settings
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "-O2")

set(MODULE_NAME _emvs_module)  # Name of the nanobind module (must be the same as in export.cpp)
set(INSTALL_DIR cpp_emvs)      # Installation directory (where to put the CPython modules)

# ---- nanobind preamble ---- #

# nanobind setup
set(Python_FIND_STRATEGY LOCATION)
set(Python_FIND_VIRTUALENV ONLY)
find_package(Python 3.13 REQUIRED
    COMPONENTS          Interpreter Development.Module
    OPTIONAL_COMPONENTS Development.SABIModule
)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()
message(STATUS "Found Python executable: ${Python_EXECUTABLE}")
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind REQUIRED)

# nanobind bindings
nanobind_add_module(${MODULE_NAME} "src/export.cpp")
# Python typing
nanobind_add_stub(
    ${MODULE_NAME}_stub
    MODULE ${MODULE_NAME}
    MARKER_FILE py.typed
    OUTPUT ${MODULE_NAME}.pyi
    PYTHON_PATH $<TARGET_FILE_DIR:${MODULE_NAME}>
    DEPENDS ${MODULE_NAME}
)

# ---- External dependencies ---- #

# xtensor (requires a valid vcpkg installation)
find_package(xtensor CONFIG REQUIRED)
# xtensor-blas
find_package(xtensor-blas CONFIG REQUIRED)
add_definitions(-DHAVE_CBLAS=1)
# BLAS implementation
if (WIN32)
    find_package(OpenBLAS REQUIRED)
    set(BLAS_LIBRARIES ${CMAKE_INSTALL_PREFIX}${OpenBLAS_LIBRARIES})
else()
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
endif()
# xtensor nanobind bindings
add_library(xtensor_nanobind INTERFACE)
target_include_directories(xtensor_nanobind INTERFACE "external/xtensor_nanobind")
# nanoflann
find_package(nanoflann CONFIG REQUIRED)

# ---- Static libraries ---- #

###

# Directories
set(UTIL "util")
set(DAISY "daisy_descriptor")
set(CAMERA "camera")
set(DEPTH "depth_estimation")
set(POINT "point")
set(CONSISTENCY "consistency_filter")
set(ACCURACY "accuracy")

# -- util -- #

add_library(util INTERFACE)
target_include_directories(util INTERFACE "src/${UTIL}/")
target_link_libraries(util INTERFACE xtensor nanoflann::nanoflann)

# -- daisy -- #

add_library(daisy STATIC "src/${DAISY}/XFastDaisySampler.cpp")

target_compile_options(daisy PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(daisy PRIVATE util)
target_include_directories(daisy PUBLIC "src/${DAISY}")

# -- camera -- #

add_library(camera STATIC "src/${CAMERA}/XCamera.cpp")

target_compile_options(camera PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(camera PRIVATE util)
target_include_directories(camera PUBLIC "src/${CAMERA}")

# -- depth -- #

add_library(depth STATIC 
    "src/${DEPTH}/NonUniformSpaceSampler.cpp" 
    "src/${DEPTH}/XDepthEstimator.cpp"
)

target_compile_options(depth PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(depth PRIVATE util camera daisy)
target_include_directories(depth PUBLIC "src/${DEPTH}")

# -- point -- #

add_library(point INTERFACE)
target_include_directories(point INTERFACE "src/${POINT}/")
target_link_libraries(point INTERFACE xtensor)

# -- consistency -- #

add_library(consistency STATIC "src/${CONSISTENCY}/XConsistencyFilter.cpp")

target_compile_options(consistency PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(consistency PRIVATE util point camera xtensor)
target_include_directories(consistency PUBLIC "src/${CONSISTENCY}")

# -- accuracy -- #

add_library(accuracy STATIC "src/${ACCURACY}/xcalculate_error.cpp")

target_compile_options(accuracy PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(accuracy PRIVATE util point camera xtensor)
target_include_directories(accuracy PUBLIC "src/${ACCURACY}")

###

# Link libraries
target_link_libraries(${MODULE_NAME} PUBLIC xtensor xtensor-blas ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
target_link_libraries(${MODULE_NAME} PRIVATE xtensor_nanobind util daisy camera depth point consistency accuracy)

# -- Installation -- #

# Install the Python module
set(CMAKE_INSTALL_PREFIX "../../..")
install(TARGETS ${MODULE_NAME} DESTINATION ${INSTALL_DIR})
install(FILES "build/${MODULE_NAME}.pyi" DESTINATION ${INSTALL_DIR})
install(FILES "build/py.typed" DESTINATION ${INSTALL_DIR})

# -- Testing -- #

# testing
add_executable(test "src/test.cpp")
target_link_libraries(test PUBLIC xtensor daisy util camera depth)