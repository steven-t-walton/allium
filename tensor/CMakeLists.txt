# Optional tensor train (TT) component of allium: the tensor sweep and its HOLO
# driver tensor_green. Built only with -DENABLE_TENSOR=ON; requires BoBa (TT
# library, https://github.com/llnl/BoBa, compiled here from source) and Eigen.
#
#   cmake .. -DENABLE_TENSOR=ON -DBOBA_DIR=<BoBa source dir> -DEIGEN_INCLUDE_DIR=<dir containing Eigen/>
#
# TENSOR_CXX_FLAGS adds compiler flags to the tensor targets only (allium itself is
# unchanged). The dense kernels of the sweep (Eigen, small unfoldings and 4 x 4 local
# solves) run faster with 256 bit vectors than with AVX-512 on Intel Sapphire Rapids,
# so there use -DTENSOR_CXX_FLAGS="-march=sapphirerapids -mno-avx512f" (README.md).

set(BOBA_DIR "" CACHE PATH "BoBa source directory (contains source/boba.cpp and include/)")
set(EIGEN_INCLUDE_DIR "" CACHE PATH "Directory containing Eigen/")
set(TENSOR_CXX_FLAGS "" CACHE STRING "Extra compiler flags for the tensor targets, e.g. -march=... -mno-avx512f")
if (NOT EXISTS "${BOBA_DIR}/source/boba.cpp")
	message(FATAL_ERROR "ENABLE_TENSOR requires BOBA_DIR (BoBa source directory), got '${BOBA_DIR}'")
endif()
if (NOT EXISTS "${EIGEN_INCLUDE_DIR}/Eigen/Dense")
	message(FATAL_ERROR "ENABLE_TENSOR requires EIGEN_INCLUDE_DIR (directory containing Eigen/), got '${EIGEN_INCLUDE_DIR}'")
endif()
find_package(MPI REQUIRED COMPONENTS CXX)
separate_arguments(TENSOR_FLAGS_LIST UNIX_COMMAND "${TENSOR_CXX_FLAGS}")

# BoBa, compiled once for all tensor targets (CPU build with Eigen tensors)
add_library(allium_boba STATIC ${BOBA_DIR}/source/boba.cpp)
target_compile_definitions(allium_boba PUBLIC BOBA_ENABLE_EIGEN BOBA_CPU BOBA_EIGEN_TENSOR)
target_include_directories(allium_boba PUBLIC ${BOBA_DIR}/include)
target_include_directories(allium_boba SYSTEM PUBLIC ${BOBA_DIR}/include/BOBA ${EIGEN_INCLUDE_DIR})
target_link_libraries(allium_boba PUBLIC allium MPI::MPI_CXX)
target_compile_options(allium_boba PRIVATE ${TENSOR_FLAGS_LIST})

# header-only tensor sweep (kernel, moments, Anderson acceleration, global TT tools)
add_library(allium_tensor INTERFACE)
target_include_directories(allium_tensor INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(allium_tensor INTERFACE allium_boba)

# drivers: tensor_green (HOLO TRT with the tensor sweep), tensor_sweep (standalone
# sweep example and timing), and the unit check of the sweep
foreach(target tensor_green tensor_sweep)
	add_executable(${target} exe/${target}.cpp)
	target_link_libraries(${target} PRIVATE allium_tensor)
	target_compile_options(${target} PRIVATE ${TENSOR_FLAGS_LIST})
endforeach()
add_executable(test_tensor_sweep test/test_tensor_sweep.cpp)
target_link_libraries(test_tensor_sweep PRIVATE allium_tensor)
target_compile_options(test_tensor_sweep PRIVATE ${TENSOR_FLAGS_LIST})
if (ENABLE_UNIT_TESTS)
	# the check returns nonzero on failure (final_check in src/checks.hpp); this
	# directory is added before allium's tests block, so enable testing here too
	enable_testing()
	add_test(NAME tensor_sweep COMMAND test_tensor_sweep)
endif()
