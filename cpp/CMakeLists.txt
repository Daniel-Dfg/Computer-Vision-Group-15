cmake_minimum_required(VERSION 3.19)
project(emvs LANGUAGES CXX)

# C++ compiler settings
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "-O2")

# nanobind setup
set(Python_FIND_STRATEGY LOCATION)
set(Python_FIND_VIRTUALENV FIRST)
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

set(MODULE_NAME _emvs_module)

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

# xtensor (requires an active conda environment)
find_package(xtensor CONFIG REQUIRED)
target_link_libraries(${MODULE_NAME} PRIVATE xtensor)

set(INSTALL_DIR cpp_emvs)

# Install the Python module
set(CMAKE_INSTALL_PREFIX "../../src")
install(TARGETS ${MODULE_NAME} DESTINATION ${INSTALL_DIR})
install(FILES "build/${MODULE_NAME}.pyi" DESTINATION ${INSTALL_DIR})