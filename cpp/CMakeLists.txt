cmake_minimum_required(VERSION 3.18)

project(ISSE LANGUAGES CXX)

option(ISSE_BUILD_BENCHMARKS "Build ISSE benchmarks" OFF)

# Third-party dependencies
set(FASTFLOAT_TEST OFF CACHE BOOL "" FORCE)
set(FASTFLOAT_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(FASTFLOAT_INSTALL OFF CACHE BOOL "" FORCE)

add_subdirectory(third_party/fast_float EXCLUDE_FROM_ALL)
# add_subdirectory(third_party/eigen EXCLUDE_FROM_ALL)

add_subdirectory(io/extxyz)
add_subdirectory(helpers)

# Python bindings
find_package(Python 3.11 REQUIRED
    COMPONENTS Interpreter Development.Module
)

find_package(nanobind CONFIG REQUIRED)
find_package(Threads REQUIRED)

nanobind_add_module(_cpp NB_STATIC
    bindings/module.cpp
    bindings/extxyz.cpp
    bindings/mic_kernel.cpp
    bindings/compute_rdf.cpp
    analysis/compute_rdf.cpp
)

target_link_libraries(_cpp PRIVATE extxyz_parser)
target_link_libraries(_cpp PRIVATE mic_kernel)
target_link_libraries(_cpp PRIVATE Threads::Threads)

# Installation
install(TARGETS _cpp
    LIBRARY DESTINATION isse
    RUNTIME DESTINATION isse
)

if(ISSE_BUILD_BENCHMARKS)
  add_executable(benchmark_parser
    ${CMAKE_CURRENT_SOURCE_DIR}/../benchmarks/benchmark_parser.cpp
  )
  target_link_libraries(benchmark_parser PRIVATE extxyz_parser)
endif()
