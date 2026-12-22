#!/usr/bin/env python3
"""
PCC3 Automated Verification Suite (Pillar 3)
Verifies:
  1. ISA Invariance: -march=x86-64 vs -march=native produce 100% byte-identical .pcc3 streams
  2. Thread Invariance: --threads 1 == --threads 4 == --threads 8 produce 100% byte-identical .pcc3 streams
  3. Bit-Exact Roundtrip: LAS/VLR/EVLR/ExtraBytes (plane, extra, vegetation, simple1_4, fullwave, autzen_trim, AHN4 200k)
     and KITTI Velodyne .bin (exact float32 byte match!)
  4. Profile Coverage: both --profile max and --profile fast pass all checks
  5. Bounded-Error Guarantee: --eps 0.004 / 0.008 / 0.016 / 0.032 verify max_err <= eps + lossless attributes
"""
import os, sys, subprocess, hashlib, tempfile, shutil

REPO = os.environ.get("PCC_REPO", "/content/pcc3_work/PCC-study")
DATA = os.environ.get("PCC_DATA", "/content/pcc3_work/data")
BIN_X64 = os.path.join(REPO, "cpp/build/pcc3")
BIN_NAT = os.path.join(REPO, "cpp/build_native/pcc3")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def run(cmd, check=True):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed (rc={p.returncode}): {' '.join(cmd)}\n{p.stdout}")
    return p.stdout

def main():
    failures = []
    tmpdir = tempfile.mkdtemp(prefix="pcc3_verify_")
    try:
        # 1. Build -march=native binary if missing
        if not os.path.exists(BIN_NAT):
            print("[1/5] Building -march=native binary for ISA-invariance check...", flush=True)
            bdir = os.path.join(REPO, "cpp/build_native")
            run(["cmake", "-S", os.path.join(REPO, "cpp"), "-B", bdir, "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release",
                 "-DCMAKE_CXX_FLAGS=-O3 -march=native -fwrapv -ffp-contract=off"])
            run(["ninja", "-C", bdir, "pcc3", "-j8"])
        else:
            print("[1/5] Reusing existing -march=native binary.", flush=True)

        # 2. ISA Invariance + Profile Coverage + Bit-Exact LAS/VLR/EVLR/ExtraBytes & KITTI .bin
        print("\n[2/5] ISA Invariance (x86-64 vs native) + Bit-Exact Roundtrip...", flush=True)
        test_files = [
            ("plane.laz",         os.path.join(DATA, "small/plane.laz"), 0),
            ("extra.laz",         os.path.join(DATA, "small/extra.laz"), 0),
            ("vegetation.las",    os.path.join(DATA, "small/vegetation_1_3.las"), 0),
            ("simple1_4.las",     os.path.join(DATA, "small/simple1_4.las"), 0),
            ("fullwave.laz",      os.path.join(DATA, "small/fullwave.laz"), 0),
            ("autzen_trim.laz",   os.path.join(DATA, "small/autzen_trim.laz"), 0),
            ("ahn4_200k.laz",     os.path.join(DATA, "als/ahn4_31HZ1_20.LAZ"), 200000),
            ("kitti_000000.bin",  os.path.join(DATA, "kitti/2011_09_26/2011_09_26_drive_0001_sync/velodyne_points/data/0000000000.bin"), 0),
        ]

        for name, fp, maxn in test_files:
            if not os.path.exists(fp):
                failures.append(f"MISSING {fp}")
                continue
            for prof in ["max", "fast"]:
                out_x64 = os.path.join(tmpdir, f"{name}.{prof}.x64.pcc3")
                out_nat = os.path.join(tmpdir, f"{name}.{prof}.nat.pcc3")
                extra = ["--max", str(maxn)] if maxn > 0 else []
                run([BIN_X64, "pack", fp, out_x64, "--profile", prof, "--chunk", "50000", "--threads", "4", "--verify"] + extra)
                run([BIN_NAT, "pack", fp, out_nat, "--profile", prof, "--chunk", "50000", "--threads", "4", "--verify"] + extra)
                h1, h2 = sha256_file(out_x64), sha256_file(out_nat)
                if h1 != h2:
                    failures.append(f"ISA MISMATCH {name} ({prof}): {h1} != {h2}")
                else:
                    print(f"  PASS ISA+RT  {name:18s} prof={prof:4s} sha256={h1[:16]}... bytes={os.path.getsize(out_x64)}", flush=True)

                # For KITTI .bin, also verify exact raw .bin byte match via unpack!
                if name.endswith(".bin") and prof == "max":
                    rec_bin = os.path.join(tmpdir, "kitti_rec.bin")
                    run([BIN_X64, "unpack", out_x64, rec_bin, "--threads", "4"])
                    hb1, hb2 = sha256_file(fp), sha256_file(rec_bin)
                    if hb1 != hb2:
                        failures.append(f"KITTI RAW BIN MISMATCH: {hb1} != {hb2}")
                    else:
                        print(f"  PASS KITTI RAW .bin BYTE-EXACT sha256={hb1[:16]}...", flush=True)

        # 3. Thread Invariance: threads 1 vs 4 vs 8
        print("\n[3/5] Thread-Count Invariance (threads=1 vs 4 vs 8)...", flush=True)
        ahn4 = os.path.join(DATA, "als/ahn4_31HZ1_20.LAZ")
        for prof in ["max", "fast"]:
            hashes = {}
            for th in [1, 4, 8]:
                outp = os.path.join(tmpdir, f"ahn4_{prof}_t{th}.pcc3")
                run([BIN_X64, "pack", ahn4, outp, "--max", "400000", "--profile", prof, "--chunk", "100000", "--threads", str(th), "--verify"])
                hashes[th] = sha256_file(outp)
            if len(set(hashes.values())) != 1:
                failures.append(f"THREAD MISMATCH ({prof}): {hashes}")
            else:
                print(f"  PASS THREADS 1==4==8 prof={prof:4s} sha256={hashes[1][:16]}...", flush=True)

        # 4. Bounded-Error Guarantee (--eps 0.004 / 0.008 / 0.016 / 0.032) + ISA match
        print("\n[4/5] Bounded-Error Mode (--eps) + ISA Invariance...", flush=True)
        for eps in ["0.004", "0.008", "0.016", "0.032"]:
            out_v = run([BIN_X64, "verify", ahn4, "--max", "200000", "--profile", "max", "--chunk", "50000", "--threads", "4", "--eps", eps])
            out_x = os.path.join(tmpdir, f"eps_{eps}_x64.pcc3")
            out_n = os.path.join(tmpdir, f"eps_{eps}_nat.pcc3")
            run([BIN_X64, "pack", ahn4, out_x, "--max", "200000", "--profile", "max", "--chunk", "50000", "--threads", "4", "--eps", eps, "--verify"])
            run([BIN_NAT, "pack", ahn4, out_n, "--max", "200000", "--profile", "max", "--chunk", "50000", "--threads", "4", "--eps", eps, "--verify"])
            h1, h2 = sha256_file(out_x), sha256_file(out_n)
            if h1 != h2 or "VERIFY_LOSSY OK" not in out_v:
                failures.append(f"EPS FAIL eps={eps}: h1={h1} h2={h2} out={out_v}")
            else:
                print(f"  PASS EPS={eps} ISA=OK | {out_v.strip()}", flush=True)

        # 5. Summary
        print("\n[5/5] Summary", flush=True)
        if failures:
            print("FAILED:", flush=True)
            for f in failures:
                print("  -", f, flush=True)
            sys.exit(1)
        print("ALL PCC3 VERIFICATION CHECKS PASSED (ISA=OK, THREADS=1/4/8=OK, LAS/EVLR=OK, KITTI_BIN=OK, EPS=OK)!", flush=True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

if __name__ == "__main__":
    main()
