cmake_minimum_required(VERSION 3.25)

project(octoling
    VERSION 0.1.0
    DESCRIPTION "Hardened Metal 4.1 Inference Engine for Inkling 2 Mini on 128 GB Apple M5 Max"
    LANGUAGES CXX OBJCXX
)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_OBJCXX_STANDARD 23)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Help find_package / find_library discover Homebrew packages on Apple Silicon
if(EXISTS "/opt/homebrew")
    list(PREPEND CMAKE_PREFIX_PATH "/opt/homebrew")
endif()

option(OCTOLING_BUILD_TESTS "Build octoling unit and integration tests" ON)

if(OCTOLING_BUILD_TESTS)
    enable_testing()
endif()

# Shared header-only interface library for all octoling modules
add_library(octoling_headers INTERFACE)
target_include_directories(octoling_headers
    INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_features(octoling_headers INTERFACE cxx_std_23)

# Standard warning flags (applied per-target so external SYSTEM headers stay clean)
add_library(octoling_warnings INTERFACE)
target_compile_options(octoling_warnings
    INTERFACE
        -Wall
        -Wextra
        -Wno-unused-parameter
)

# Guarded optional module subdirectories in topological dependency order
set(OCTOLING_MODULES "metal;packer;frontend;kv_radix;ane;kernels;engine;scheduler;cli"
    CACHE STRING "Ordered list of octoling modules to include if present")

foreach(octoling_module IN LISTS OCTOLING_MODULES)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/${octoling_module}/CMakeLists.txt")
        add_subdirectory("src/${octoling_module}")
    endif()
endforeach()
