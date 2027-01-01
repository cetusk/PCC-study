cmake_minimum_required(VERSION 3.16)
project(pccnorm CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# -fwrapv: 符号つき整数の桁あふれを「2 の補数で折り返す」と定める。予測と残差の
# 足し引きは、壊れた入力や実数のビット列（2^62 を超える値）で桁あふれしうる。
# 未定義のままだと符号器と復号器が別の最適化を受けて食い違いうるので、定義しておく。
# -ffp-contract=off: 掛け算と足し算を 1 命令（FMA）にまとめない。まとめるかどうかは
# CPU と最適化で変わり、座標や予測子の倍精度の値が機械ごとに食い違う。符号器と
# 復号器が別の機械で走っても同じ値を得るために、IEEE の順どおりに計算させる。
# PCC_MARCH: 命令セット。既定は x86-64（SSE2 だけ。どの x86-64 機でも動く）。
# 以前は native（建てた機械の命令セット）だったが、x86-64 で建てても器と復号結果は
# 59/59 件同じで（python/exp_isa.py）、15 件の中央 200 万点で符号化はむしろ −8.5%
# （交互 3 回の最小。data/work/grid/ab_native_x86_v20.log）だったので替えた。
# 命令セットに依らないことは verify_suite の isa で、native で建てた cpp/build_native と比べて確かめる。
set(PCC_MARCH "x86-64" CACHE STRING "-march に渡す値")
option(PCC_STANDALONE "Build zero-dependency BitPCC CLI (pcc3) and 4D benchmark without LASzip/Zstd/GUDHI" OFF)
find_package(Threads REQUIRED)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=${PCC_MARCH};-Wall;-Wextra;-fwrapv;-ffp-contract=off>")
  else()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-fwrapv;-ffp-contract=off>")
  endif()
endif()

if(PCC_STANDALONE)
  add_library(pcc_standalone STATIC
    wasm/las_wasm.cpp
    src/frame.cpp
    src/grid.cpp
    src/normalize.cpp
  )
  target_include_directories(pcc_standalone PUBLIC include)
  target_compile_definitions(pcc_standalone PUBLIC PCC3_NO_ZSTD PCC3_NO_LAS_STREAM)
  target_link_libraries(pcc_standalone PUBLIC Threads::Threads)

  add_executable(pcc3 src/pcc3_cli.cpp)
  target_link_libraries(pcc3 PRIVATE pcc_standalone)

  add_executable(pcc7_bench_dyn4d src/pcc7_bench_dyn4d.cpp)
  target_include_directories(pcc7_bench_dyn4d PRIVATE include)
  target_link_libraries(pcc7_bench_dyn4d PRIVATE Threads::Threads)
  return()
endif()

set(LASZIP_ROOT "$ENV{HOME}/tools/laszip-install" CACHE PATH "LASzip install prefix")

add_library(pcc_core
  src/rangecoder.cpp
  src/las.cpp
  src/normalize.cpp
  src/pccfile.cpp
  src/geom.cpp
  src/analysis.cpp
  src/budget.cpp
  src/persist.cpp
  src/diff.cpp
  src/attr.cpp
  src/distort.cpp
  src/surfcode.cpp
  src/frame.cpp
  src/pcc2.cpp
  src/scanmodel.cpp
  src/grid.cpp
)
target_include_directories(pcc_core PUBLIC include ${LASZIP_ROOT}/include
  $ENV{HOME}/tools/ext/gudhi.3.10.1/include /usr/include/eigen3)
target_link_directories(pcc_core PUBLIC ${LASZIP_ROOT}/lib)
target_link_libraries(pcc_core PUBLIC laszip zstd gmp mpfr)
set(CMAKE_BUILD_RPATH ${LASZIP_ROOT}/lib)
set(CMAKE_INSTALL_RPATH ${LASZIP_ROOT}/lib)

add_executable(pccnorm src/main.cpp)
target_link_libraries(pccnorm pcc_core)

add_executable(test_rangecoder tests/test_rangecoder.cpp)
target_link_libraries(test_rangecoder pcc_core)

# --- PCC3 targets ---
add_executable(pcc3 src/pcc3_cli.cpp)
target_link_libraries(pcc3 pcc_core)

add_executable(pcc3_bench_geom src/pcc3_bench_geom.cpp)
target_link_libraries(pcc3_bench_geom pcc_core)

add_executable(pcc3_bench_scale src/bench_phase_b_scale.cpp)
target_link_libraries(pcc3_bench_scale pcc_core)

add_executable(pcc3_bench_full src/pcc3_bench_full.cpp)
target_link_libraries(pcc3_bench_full pcc_core)

add_executable(pcc7_bench_dyn4d src/pcc7_bench_dyn4d.cpp)
target_link_libraries(pcc7_bench_dyn4d pcc_core)

# --- Optional GPU Acceleration (CUDA Tier 1 / Tier 2 / Tier 3) ---
option(ENABLE_CUDA "Build CUDA GPU acceleration benchmark (Tier 1-3)" OFF)
if(ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  target_sources(pcc3 PRIVATE src/pcc3_gpu_dispatch.cu)
  target_compile_definitions(pcc3 PRIVATE PCC3_USE_CUDA)
  target_compile_options(pcc3 PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-Xcompiler=-fwrapv,-ffp-contract=off>")
  add_executable(pcc3_bench_gpu src/pcc3_bench_gpu.cu)
  target_include_directories(pcc3_bench_gpu PRIVATE include include/pcc3)
  target_compile_options(pcc3_bench_gpu PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-Xcompiler=-fwrapv,-ffp-contract=off>")
  target_link_libraries(pcc3_bench_gpu PRIVATE pcc_core)
endif()
