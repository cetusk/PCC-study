// PCC4 Track D: Blind Pure-Integer Q16 6-DoF Rigid Ego-Motion Estimator & CORDIC Helpers
//   - Encoder-side blind voxel-hashed ICP + Horn unit-quaternion solver (zero external odometry/IMU)
//   - Decoder executes ZERO floats, ZERO libm (pure 36-byte Q16 integer rigid transform)
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace pcc4_4d {

struct EgoTransformQ16 {
    int32_t R_q16[9] = {65536, 0, 0,  0, 65536, 0,  0, 0, 65536};
    int32_t t_mm[3]  = {0, 0, 0};
};

// Encoder-only fast blind 6-DoF rigid ego-motion estimation (coarse-to-fine voxel-hash ICP + Horn quaternion)
static inline bool estimate_ego_motion_blind(
    const int64_t* pX, const int64_t* pY, const int64_t* pZ, size_t np,
    const int64_t* cX, const int64_t* cY, const int64_t* cZ, size_t nc,
    EgoTransformQ16& out_T)
{
    out_T = EgoTransformQ16{};
    if (np < 200 || nc < 200) return false;

    struct P3 { double x, y, z; };
    std::vector<P3> P, Q;
    size_t sp = std::max<size_t>(1, np / 3200);
    size_t sc = std::max<size_t>(1, nc / 6400);
    for (size_t i = 0; i < np; i += sp) {
        double x = (double)pX[i], y = (double)pY[i], z = (double)pZ[i];
        double r2 = x*x + y*y + z*z;
        if (r2 > 3000.0*3000.0 && r2 < 35000.0*35000.0) P.push_back({x, y, z});
    }
    for (size_t i = 0; i < nc; i += sc) {
        double x = (double)cX[i], y = (double)cY[i], z = (double)cZ[i];
        double r2 = x*x + y*y + z*z;
        if (r2 > 3000.0*3000.0 && r2 < 35000.0*35000.0) Q.push_back({x, y, z});
    }
    if (P.size() < 200 || Q.size() < 200) return false;

    auto solve_kabsch = [](const double H[3][3], double R[3][3]) {
        double N[4][4]{};
        double sxx = H[0][0], sxy = H[0][1], sxz = H[0][2];
        double syx = H[1][0], syy = H[1][1], syz = H[1][2];
        double szx = H[2][0], szy = H[2][1], szz = H[2][2];
        N[0][0] = sxx + syy + szz;
        N[0][1] = N[1][0] = syz - szy;
        N[0][2] = N[2][0] = szx - sxz;
        N[0][3] = N[3][0] = sxy - syx;
        N[1][1] = sxx - syy - szz;
        N[1][2] = N[2][1] = sxy + syx;
        N[1][3] = N[3][1] = szx + sxz;
        N[2][2] = -sxx + syy - szz;
        N[2][3] = N[3][2] = syz + szy;
        N[3][3] = -sxx - syy + szz;

        double V[4][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};
        for (int sweep = 0; sweep < 12; ++sweep) {
            for (int p = 0; p < 3; ++p) {
                for (int q = p + 1; q < 4; ++q) {
                    double apq = N[p][q];
                    if (std::abs(apq) < 1e-12) continue;
                    double tau = (N[q][q] - N[p][p]) / (2.0 * apq);
                    double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                    double app = N[p][p], aqq = N[q][q];
                    N[p][p] = app - t * apq; N[q][q] = aqq + t * apq; N[p][q] = N[q][p] = 0.0;
                    for (int r = 0; r < 4; ++r) {
                        if (r != p && r != q) {
                            double arp = N[r][p], arq = N[r][q];
                            N[r][p] = N[p][r] = c * arp - s * arq;
                            N[r][q] = N[q][r] = s * arp + c * arq;
                        }
                        double vrp = V[r][p], vrq = V[r][q];
                        V[r][p] = c * vrp - s * vrq;
                        V[r][q] = s * vrp + c * vrq;
                    }
                }
            }
        }
        int best = 0;
        for (int i = 1; i < 4; ++i) if (N[i][i] > N[best][best]) best = i;
        double qw = V[0][best], qx = V[1][best], qy = V[2][best], qz = V[3][best];
        double nrm = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
        if (nrm > 1e-12) { qw /= nrm; qx /= nrm; qy /= nrm; qz /= nrm; }
        R[0][0] = 1 - 2*(qy*qy + qz*qz); R[0][1] = 2*(qx*qy - qz*qw);     R[0][2] = 2*(qx*qz + qy*qw);
        R[1][0] = 2*(qx*qy + qz*qw);     R[1][1] = 1 - 2*(qx*qx + qz*qz); R[1][2] = 2*(qy*qz - qx*qw);
        R[2][0] = 2*(qx*qz - qy*qw);     R[2][1] = 2*(qy*qz + qx*qw);     R[2][2] = 1 - 2*(qx*qx + qy*qy);
    };

    struct VHash {
        double inv_cell = 1.0;
        enum : uint32_t { HSZ = 1u << 15, HMSK = HSZ - 1u };
        std::vector<int64_t> key;
        std::vector<int32_t> head, next;
        void build(const std::vector<P3>& pts, double cell_mm) {
            inv_cell = 1.0 / cell_mm;
            key.assign(HSZ, (1LL << 62));
            head.assign(HSZ, -1);
            next.assign(pts.size(), -1);
            for (size_t i = 0; i < pts.size(); ++i) {
                int64_t ix = (int64_t)std::floor(pts[i].x * inv_cell);
                int64_t iy = (int64_t)std::floor(pts[i].y * inv_cell);
                int64_t iz = (int64_t)std::floor(pts[i].z * inv_cell);
                int64_t k = ((ix & 0x1FFFFFLL) << 42) | ((iy & 0x1FFFFFLL) << 21) | (iz & 0x1FFFFFLL);
                uint32_t h = (uint32_t)(((uint64_t)k * 11400714819323198485ULL) >> 49) & HMSK;
                while (head[h] != -1 && key[h] != k) h = (h + 1u) & HMSK;
                key[h] = k;
                next[i] = head[h];
                head[h] = (int32_t)i;
            }
        }
        int32_t nearest(const std::vector<P3>& pts, double x, double y, double z, double max_d2) const {
            int64_t bx = (int64_t)std::floor(x * inv_cell);
            int64_t by = (int64_t)std::floor(y * inv_cell);
            int64_t bz = (int64_t)std::floor(z * inv_cell);
            int32_t best_i = -1; double best_d2 = max_d2;
            for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz) {
                int64_t k = (((bx+dx) & 0x1FFFFFLL) << 42) | (((by+dy) & 0x1FFFFFLL) << 21) | ((bz+dz) & 0x1FFFFFLL);
                uint32_t h = (uint32_t)(((uint64_t)k * 11400714819323198485ULL) >> 49) & HMSK;
                while (head[h] != -1 && key[h] != k) h = (h + 1u) & HMSK;
                if (head[h] == -1) continue;
                for (int32_t j = head[h]; j != -1; j = next[(size_t)j]) {
                    double ex = pts[(size_t)j].x - x, ey = pts[(size_t)j].y - y, ez = pts[(size_t)j].z - z;
                    double d2 = ex*ex + ey*ey + ez*ez;
                    if (d2 < best_d2) { best_d2 = d2; best_i = j; }
                }
            }
            return best_i;
        }
    };

    double R[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    double t[3] = {0, 0, 0};
    VHash vh_coarse, vh_fine;
    vh_coarse.build(Q, 1200.0);
    vh_fine.build(Q, 450.0);

    size_t last_inliers = 0;
    for (int it = 0; it < 14; ++it) {
        const VHash& vh = (it >= 5) ? vh_fine : vh_coarse;
        double thr = (it < 3) ? 1800.0 : (it < 6 ? 900.0 : (it < 10 ? 500.0 : 300.0));
        double thr2 = thr * thr;

        std::vector<P3> A, B;
        A.reserve(P.size()); B.reserve(P.size());
        double ax = 0, ay = 0, az = 0, bx = 0, by = 0, bz = 0;
        for (const auto& p : P) {
            double wx = R[0][0]*p.x + R[0][1]*p.y + R[0][2]*p.z + t[0];
            double wy = R[1][0]*p.x + R[1][1]*p.y + R[1][2]*p.z + t[1];
            double wz = R[2][0]*p.x + R[2][1]*p.y + R[2][2]*p.z + t[2];
            int32_t j = vh.nearest(Q, wx, wy, wz, thr2);
            if (j < 0) continue;
            A.push_back({wx, wy, wz});
            B.push_back(Q[(size_t)j]);
            ax += wx; ay += wy; az += wz;
            bx += Q[(size_t)j].x; by += Q[(size_t)j].y; bz += Q[(size_t)j].z;
        }
        last_inliers = A.size();
        if (last_inliers < 150) break;
        double invN = 1.0 / (double)last_inliers;
        ax *= invN; ay *= invN; az *= invN;
        bx *= invN; by *= invN; bz *= invN;

        double H[3][3]{};
        for (size_t i = 0; i < last_inliers; ++i) {
            double da[3] = {A[i].x - ax, A[i].y - ay, A[i].z - az};
            double db[3] = {B[i].x - bx, B[i].y - by, B[i].z - bz};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    H[r][c] += da[r] * db[c];
        }
        double dR[3][3]{};
        solve_kabsch(H, dR);
        double dt[3] = {
            bx - (dR[0][0]*ax + dR[0][1]*ay + dR[0][2]*az),
            by - (dR[1][0]*ax + dR[1][1]*ay + dR[1][2]*az),
            bz - (dR[2][0]*ax + dR[2][1]*ay + dR[2][2]*az)
        };
        double nR[3][3]{};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                nR[r][c] = dR[r][0]*R[0][c] + dR[r][1]*R[1][c] + dR[r][2]*R[2][c];
        double nt[3] = {
            dR[0][0]*t[0] + dR[0][1]*t[1] + dR[0][2]*t[2] + dt[0],
            dR[1][0]*t[0] + dR[1][1]*t[1] + dR[1][2]*t[2] + dt[1],
            dR[2][0]*t[0] + dR[2][1]*t[1] + dR[2][2]*t[2] + dt[2]
        };
        for (int r = 0; r < 3; ++r) {
            t[r] = nt[r];
            for (int c = 0; c < 3; ++c) R[r][c] = nR[r][c];
        }
    }

    if (last_inliers < 400) return false;
    for (int r = 0; r < 3; ++r) {
        out_T.t_mm[r] = (int32_t)std::llround(t[r]);
        for (int c = 0; c < 3; ++c)
            out_T.R_q16[r * 3 + c] = (int32_t)std::llround(R[r][c] * 65536.0);
    }
    return true;
}

} // namespace pcc4_4d
