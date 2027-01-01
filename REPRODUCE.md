# Reproducing BitPCC (v0.1.0)

This guide reproduces the paper **BitPCC: Zero-Weight, Pure-Integer, Bit-Exact Deterministic 3D/4D Point Cloud Compression across CPU, CUDA, and WebAssembly** (`paper/bitpcc_full_paper.pdf`), its C++17 / CUDA / WebAssembly engine, its cross-compiler SHA-256 bit-determinism checks, and its benchmarks.

---

## 1. Zero-Dependency Standalone C++17 Build

Requirements: CMake >= 3.16 and a C++17 compiler (`g++` >= 9 or `clang++` >= 13). Zero external libraries (`LASzip`, `Zstd`, `GUDHI`, `GMP`, `Eigen`) are required for the standalone build, which supports `.ply`, KITTI `.bin`, and uncompressed `.las` 1.0–1.4.

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DPCC_STANDALONE=ON
cmake --build cpp/build -j
```

> All targets compile with `-fwrapv -ffp-contract=off` and invoke zero `libm` functions on decode, guaranteeing bit-exact archive identity across GCC/Clang, `x86-64`/`native`, CUDA, and WebAssembly.

---

## 2. One-Command Verification & Cross-Compiler SHA-256 Identity

Run the zero-external-data verifier (Python 3 standard library only):

```bash
python3 scripts/verify_repro.py --build-dir cpp/build
```

To verify **cross-compiler / cross-ISA bit-exact identity** (`GCC -march=x86-64` == `Clang -march=native`):

```bash
cmake -S cpp -B cpp/build_clang -DCMAKE_BUILD_TYPE=Release -DPCC_STANDALONE=ON \
  -DCMAKE_CXX_COMPILER=clang++ -DPCC_MARCH=native
cmake --build cpp/build_clang -j
python3 scripts/verify_repro.py --build-dir cpp/build --compare-bin cpp/build_clang/pcc3
```

### Single-File CLI Usage

```bash
# Static 3D color point cloud (OctRG + 3-Ring Lod-ARMA, multiset bit-exact)
./cpp/build/pcc3 pack input.ply output.pcc3 --order-free --profile max --verify

# GPU-compatible pure-integer bitstream (CPU == CUDA SHA-256 identical)
./cpp/build/pcc3 pack input.ply output_gpu.pcc3 --order-free --profile gpu --verify

# Blind order-preserving rotating LiDAR (100% raw .bin SHA-256 preserved)
./cpp/build/pcc3 pack 0000000000.bin scan.pcc3 --profile max --verify

# Inspect O(1) footer & chunk 3D bounding boxes / partial BBox decode
./cpp/build/pcc3 info output.pcc3 --chunks
./cpp/build/pcc3 unpack output.pcc3 restored.ply --threads 4
```

---

## 3. Full LAS/LAZ Out-of-Core Streaming & CUDA GPU Build

For compressed `.laz` streaming (`AHN3/4/5`, `autzen-2023`, `workshop`, `red-rocks`) and Tesla T4 / NVIDIA CUDA acceleration (`CUDA Toolkit >= 11.5`):

```bash
# Install LASzip, Zstd, and optional full benchmark dependencies (Linux)
bash scripts/setup.sh

# Full CPU build (LASzip + Zstd streaming + all benchmark binaries)
cmake -S cpp -B cpp/build_full -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C cpp/build_full

# Full CUDA GPU build (CPU == CUDA SHA-256 identical)
cmake -S cpp -B cpp/build_cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON
ninja -C cpp/build_cuda pcc3 pcc3_bench_gpu
```

Public datasets referenced in Tables 1–4 of the paper are not redistributed in this archive and are obtained from their official providers (see `NOTICE`):
- **8iVFB v2** (`longdress`, `loot`, `redandblack`, `soldier`) and **Owlii** (`dancer_vox11`)
- **ScanNet** (`scannet_test_033`) and **SensatUrban** (`sensat_urban_test_040`)
- **KITTI Raw** (`2011_09_26_drive_0001_sync`)
- **AHN3 / AHN4 / AHN5** (`geotiles.citg.tudelft.nl`) & PDAL/Entwine public LAS/LAZ tiles

---

## 4. Optional: WebAssembly Build & Paper PDF Compilation

- **WebAssembly (`WASM32 == Native x86-64` SHA-256 identical)** (requires Emscripten `emsdk`):
  ```bash
  bash cpp/wasm/build_wasm.sh
  ```
- **Paper PDF** (requires `pdflatex` with TeX Live + TikZ + `booktabs`):
  ```bash
  cd paper
  pdflatex -interaction=nonstopmode -halt-on-error bitpcc_full_paper.tex
  pdflatex -interaction=nonstopmode -halt-on-error bitpcc_full_paper.tex
  pdflatex -interaction=nonstopmode -halt-on-error bitpcc_full_paper.tex
  ```
