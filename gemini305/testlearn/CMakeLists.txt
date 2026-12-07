cmake_minimum_required(VERSION 3.16)

project(cpp_learning  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(strereo_test test1.cpp
                            stereo_pair.cpp
)