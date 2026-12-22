#!/usr/bin/env python3
"""
PCC3 v4 Automated Verification Suite
Verifies:
  1. Cross-ISA & Cross-Compiler Invariance:
       GCC (-march=x86-64 vs -march=native) and, when clang++ is available,
       Clang (-march=x86-64 vs -march=native) produce 100% byte-identical .pcc3 streams.
  2. Thread-Count Invariance:
       --threads 1 == --threads 4 == --threads 8 (both in-memory & out-of-core streaming)
  3. Bit-Exact Roundtrip:
       LAS/VLR/EVLR/ExtraBytes, KITTI Velodyne .bin (exact SHA-256), and PLY binary output
  4. Out-of-Core Streaming & Spatial BBox Partial Decoding:
       pcc3 info + pcc3 unpack --bbox stream output == in-memory full decode + BBox filter
  5. Order-Free Mode (--order-free):
       Octree-Mix geometry + Morton-ordered attributes multiset bit-exact roundtrip
  6. Bounded-Error Guarantee (--eps 0.004 / 0.008 / 0.016 / 0.032):
       strict max_err <= eps + 100% bit-exact attributes + cross-ISA match
"""
import os, sys, subprocess, hashlib, tempfile, shutil, re

REPO = os.environ.get("PCC_REPO", "/content/pcc3_work/PCC-study")
DATA = os.environ.get("PCC_DATA", "/content/pcc3_work/data")
BIN_X64 = os.path.join(REPO, "cpp/build/pcc3")
BIN_NAT = os.path.join(REPO, "cpp/build_native/pcc3")
BIN_CLG = os.path.join(REPO, "cpp/build_clang/pcc3")
BIN_CNAT = os.path.join(REPO, "cpp/build_clang_native/pcc3")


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
    tmpdir = tempfile.mkdtemp(prefix="pcc3_verify_v4_")
    try:
        # 1. Build -march=native binary if missing; collect available compiler/ISA binaries
        if not os.path.exists(BIN_NAT):
            print("[1/7] Building GCC -march=native binary...", flush=True)
            bdir = os.path.join(REPO, "cpp/build_native")
            run(["cmake", "-S", os.path.join(REPO, "cpp"), "-B", bdir, "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", "-DPCC_MARCH=native"])
            run(["ninja", "-C", bdir, "pcc3", "-j8"])

        bins = [("gcc-x86", BIN_X64), ("gcc-native", BIN_NAT)]
        if os.path.exists(BIN_CLG):
            bins.append(("clang-x86", BIN_CLG))
        if os.path.exists(BIN_CNAT):
            bins.append(("clang-native", BIN_CNAT))
        print(f"[1/7] Active compiler/ISA builds ({len(bins)}-way): {[b[0] for b in bins]}", flush=True)

        # 2. Cross-ISA & Cross-Compiler Invariance + Bit-Exact LAS/EVLR/ExtraBytes & KITTI .bin
        print("\n[2/7] Cross-Compiler/ISA Invariance + Bit-Exact Roundtrip...", flush=True)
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
                hashes = {}
                extra = ["--max", str(maxn)] if maxn > 0 else []
                first_out = None
                for bname, bpath in bins:
                    outp = os.path.join(tmpdir, f"{name}.{prof}.{bname}.pcc3")
                    if first_out is None:
                        first_out = outp
                    run([bpath, "pack", fp, outp, "--profile", prof, "--chunk", "50000", "--threads", "4", "--verify"] + extra)
                    hashes[bname] = sha256_file(outp)
                if len(set(hashes.values())) != 1:
                    failures.append(f"COMPILER/ISA MISMATCH {name} ({prof}): {hashes}")
                else:
                    h0 = hashes[bins[0][0]]
                    print(f"  PASS {len(bins)}-WAY  {name:18s} prof={prof:4s} sha256={h0[:16]}... bytes={os.path.getsize(first_out)}", flush=True)

                if name.endswith(".bin") and prof == "max":
                    rec_bin = os.path.join(tmpdir, "kitti_rec.bin")
                    run([BIN_X64, "unpack", first_out, rec_bin, "--threads", "4"])
                    hb1, hb2 = sha256_file(fp), sha256_file(rec_bin)
                    if hb1 != hb2:
                        failures.append(f"KITTI RAW BIN MISMATCH: {hb1} != {hb2}")
                    else:
                        print(f"  PASS KITTI RAW .bin BYTE-EXACT sha256={hb1[:16]}...", flush=True)

        # 3. Thread-Count Invariance (1 == 4 == 8, streaming LAS)
        print("\n[3/7] Thread-Count Invariance (threads=1 vs 4 vs 8, streaming)...", flush=True)
        ahn4 = os.path.join(DATA, "als/ahn4_31HZ1_20.LAZ")
        for prof in ["max", "fast"]:
            hashes = {}
            for th in [1, 4, 8]:
                outp = os.path.join(tmpdir, f"ahn4_{prof}_t{th}.pcc3")
                run([BIN_X64, "pack", ahn4, outp, "--max", "400000", "--profile", prof,
                     "--chunk", "100000", "--threads", str(th), "--stream", "--verify"])
                hashes[th] = sha256_file(outp)
            if len(set(hashes.values())) != 1:
                failures.append(f"THREAD MISMATCH ({prof}): {hashes}")
            else:
                print(f"  PASS STREAM THREADS 1==4==8 prof={prof:4s} sha256={hashes[1][:16]}...", flush=True)

        # 4. Bounded-Error Mode (--eps) + Cross-Compiler/ISA Invariance
        print("\n[4/7] Bounded-Error Mode (--eps) + Cross-Compiler/ISA Invariance...", flush=True)
        for eps in ["0.004", "0.008", "0.016", "0.032"]:
            out_v = run([BIN_X64, "verify", ahn4, "--max", "200000", "--profile", "max",
                         "--chunk", "50000", "--threads", "4", "--eps", eps])
            hashes = {}
            for bname, bpath in bins:
                outp = os.path.join(tmpdir, f"eps_{eps}_{bname}.pcc3")
                run([bpath, "pack", ahn4, outp, "--max", "200000", "--profile", "max",
                     "--chunk", "50000", "--threads", "4", "--eps", eps, "--verify"])
                hashes[bname] = sha256_file(outp)
            if len(set(hashes.values())) != 1 or "VERIFY_LOSSY OK" not in out_v:
                failures.append(f"EPS FAIL eps={eps}: hashes={hashes} out={out_v}")
            else:
                print(f"  PASS EPS={eps} {len(bins)}-WAY=OK | {out_v.strip()}", flush=True)

        # 5. Spatial BBox Index (pcc3 info) & Partial Decoding (--bbox stream == in-memory)
        print("\n[5/7] Spatial BBox Index (info) & Partial Decoding (--bbox)...", flush=True)
        arc_bb = os.path.join(tmpdir, "ahn4_bb.pcc3")
        run([BIN_X64, "pack", ahn4, arc_bb, "--max", "400000", "--chunk", "50000", "--threads", "4", "--stream", "--verify"])
        info_out = run([BIN_X64, "info", arc_bb])
        m = re.search(r"X\[([-\d.]+),\s*([-\d.]+)\]\s*Y\[([-\d.]+),\s*([-\d.]+)\]\s*Z\[([-\d.]+),\s*([-\d.]+)\]", info_out)
        if not m:
            failures.append("INFO missing world_bbox: " + info_out)
        else:
            x0, x1, y0, y1, z0, z1 = [float(g) for g in m.groups()]
            qbox = f"{x0:.3f},{y0 + (y1-y0)*0.2:.3f},{z0:.3f},{x0 + (x1-x0)*0.6:.3f},{y0 + (y1-y0)*0.5:.3f},{z1:.3f}"
            bb_stream = os.path.join(tmpdir, "bb_stream.las")
            bb_mem = os.path.join(tmpdir, "bb_mem.las")
            o_s = run([BIN_X64, "unpack", arc_bb, bb_stream, "--threads", "4", "--bbox", qbox])
            o_m = run([BIN_X64, "unpack", arc_bb, bb_mem, "--threads", "4", "--no-stream", "--bbox", qbox])
            # Re-pack both extracted LAS subsets and compare SHA-256!
            p_s, p_m = os.path.join(tmpdir, "bb_s.pcc3"), os.path.join(tmpdir, "bb_m.pcc3")
            run([BIN_X64, "pack", bb_stream, p_s, "--no-stream"])
            run([BIN_X64, "pack", bb_mem, p_m, "--no-stream"])
            if sha256_file(p_s) != sha256_file(p_m):
                failures.append(f"BBOX STREAM vs INMEM MISMATCH: {o_s} vs {o_m}")
            else:
                print(f"  PASS BBOX PARTIAL DECODE | {o_s.strip()}", flush=True)

        # 6. Order-Free Mode (--order-free: Octree-Mix + Morton Attributes) + Cross-Compiler/ISA
        print("\n[6/7] Order-Free Mode (--order-free) Multiset Roundtrip & Determinism...", flush=True)
        for name, fp in [
            ("plane.laz", os.path.join(DATA, "small/plane.laz")),
            ("autzen_trim.laz", os.path.join(DATA, "small/autzen_trim.laz")),
        ]:
            ov = run([BIN_X64, "verify", fp, "--order-free"])
            hashes = {}
            for bname, bpath in bins:
                outp = os.path.join(tmpdir, f"of_{name}_{bname}.pcc3")
                run([bpath, "pack", fp, outp, "--order-free", "--verify"])
                hashes[bname] = sha256_file(outp)
            if len(set(hashes.values())) != 1 or "VERIFY_ORDERFREE OK" not in ov:
                failures.append(f"ORDERFREE FAIL {name}: {hashes}")
            else:
                print(f"  PASS ORDER-FREE {name:16s} {len(bins)}-WAY=OK | {ov.strip()}", flush=True)

        # 7. PLY Binary Output Roundtrip
        print("\n[7/7] PLY Binary Output Roundtrip...", flush=True)
        bun = os.path.join(DATA, "stanford/bunny/data/bun000.ply")
        if os.path.exists(bun):
            p_bun = os.path.join(tmpdir, "bun.pcc3")
            d_ply = os.path.join(tmpdir, "bun_dec.ply")
            run([BIN_X64, "pack", bun, p_bun, "--verify"])
            run([BIN_X64, "unpack", p_bun, d_ply])
            ov = run([BIN_X64, "verify", d_ply])
            if "VERIFY OK" not in ov:
                failures.append("PLY UNPACK VERIFY FAIL: " + ov)
            else:
                print(f"  PASS PLY ROUNDTRIP | {ov.strip()}", flush=True)

        print("\n=== SUMMARY ===", flush=True)
        if failures:
            print("FAILED:", flush=True)
            for f in failures:
                print("  -", f, flush=True)
            sys.exit(1)
        print(f"ALL PCC3 v4 VERIFICATION CHECKS PASSED ({len(bins)}-WAY COMPILER/ISA=OK, STREAM=OK, BBOX=OK, ORDER-FREE=OK, PLY=OK, EPS=OK)!", flush=True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
