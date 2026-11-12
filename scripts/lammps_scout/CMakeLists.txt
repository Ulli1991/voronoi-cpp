# Standalone build of the LAMMPS scout driver against the library headers (not part of the library build).
cmake_minimum_required(VERSION 3.16)
project(lammps_scout LANGUAGES CXX)
find_package(Kokkos CONFIG REQUIRED)
add_executable(lammps_voronoi lammps_voronoi.cpp)
target_link_libraries(lammps_voronoi PRIVATE Kokkos::kokkos)
target_compile_features(lammps_voronoi PRIVATE cxx_std_17)
target_include_directories(lammps_voronoi PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src/neighbour_search
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src/voronoi_construct)
