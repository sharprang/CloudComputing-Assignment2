cmake_minimum_required(VERSION 3.16)
project(PageRank CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Eigen (header-only)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/eigen)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(pagerank
    src/main.cpp
    src/graph.cpp
    src/pagerank.cpp
    src/utils.cpp
)

# MSVC optimizations
if(MSVC)
    target_compile_options(pagerank PRIVATE /O2 /EHsc)
endif()
