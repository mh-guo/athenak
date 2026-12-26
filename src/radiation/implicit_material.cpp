// Local Newton solve for conservative gas-radiation exchange. See LICENSE.
#include <cmath>
#include <limits>
#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "eos/ideal_c2p_mhd.hpp"
#include "implicit.hpp"

namespace radiation {
namespace {
// One metric and material state per cell. The four unknowns are T=p/rho
// and the three normal-frame spatial components used by AthenaK.
struct Cell {
  Real gl[4][4], gu[4][4], transform[4][4], cov[4][4];
  Real ks, n0, D, gamma, B[3], input[4], ka, ss, ar, dt;
  int m, k, j, i, nr;

  KOKKOS_INLINE_FUNCTION
  Real Lower(int a, int n, const DualArray2D<Real>::t_dev &dir) const {
    return cov[0][a] + cov[1][a] * dir(n, 1) + cov[2][a] * dir(n, 2) + cov[3][a] * dir(n, 3);
  }

  template <class W>
  KOKKOS_INLINE_FUNCTION Real Residual(const Real x[], Real f[],
                                       const DualArray2D<Real>::t_dev &dir, const W &weight,
                                       const DvceArray5D<Real> &rhs, bool commit) const {
    Real q = 0.;
    for (int a = 1; a < 4; ++a) {
      for (int b = 1; b < 4; ++b) q += gl[a][b] * x[a] * x[b];
    }
    Real lor = sqrt(1. + q), rho = D / (lor * sqrt(-gu[0][0]));
    MHDPrim1D prim{rho, x[1], x[2], x[3], rho * x[0] / (gamma - 1.), B[0], B[1], B[2]};
    HydCons1D u;
    SingleP2C_IdealGRMHD(gl, gu, prim, gamma, u, ks);
    Real vt[4];
    for (int a = 0; a < 4; ++a) {
      vt[a] = transform[a][0] * lor;
      for (int b = 1; b < 4; ++b) vt[a] += transform[a][b] * x[b];
    }
    const Real A = dt * ka * rho / n0, S = dt * ss * rho / n0, emit = A * ar * SQR(SQR(x[0]));
    // Eliminate the comoving mean with a strictly positive denominator.
    Real num = 0., den = 0.;
    for (int n = 0; n < nr; ++n) {
      Real t = Lower(0, n, dir);
      if (fabs(t) < 1.e-14) continue;
      Real d = vt[0] - vt[1] * dir(n, 1) - vt[2] * dir(n, 2) - vt[3] * dir(n, 3);
      Real w = weight(n) / (1. + (A + S) * d);
      num += w * (4. * M_PI * d * d * rhs(m, n, k, j, i) / (n0 * t) + emit / d);
      den += w * (1. + A * d) / (d * d);
    }
    Real src = (emit + S * num / den) / (4. * M_PI);
    Real change[4] = {};
    for (int n = 0; n < nr; ++n) {
      Real t = Lower(0, n, dir);
      if (fabs(t) < 1.e-14) continue;
      Real d = vt[0] - vt[1] * dir(n, 1) - vt[2] * dir(n, 2) - vt[3] * dir(n, 3);
      Real &old = rhs(m, n, k, j, i);
      Real updated = (old + n0 * t * src / (d * d * d)) / (1. + (A + S) * d);
      Real delta = weight(n) * (updated - old);
      change[0] += delta;
      for (int a = 1; a < 4; ++a) change[a] += delta * Lower(a, n, dir) / t;
      if (commit) old = updated;
    }
    Real gas[4] = {u.e, u.mx, u.my, u.mz};
    Real err = 0.;
    for (int a = 0; a < 4; ++a) {
      Real defect = gas[a] - input[a] + change[a];
      if (!isfinite(defect)) return 1.e99;
      err = fmax(err, fabs(defect));
      f[a] = commit ? input[a] - change[a] : defect;
    }
    return err;
  }

  template <class W>
  KOKKOS_INLINE_FUNCTION bool Solve(Real x[], Real out[], const DualArray2D<Real>::t_dev &dir,
                                    const W &weight, const DvceArray5D<Real> &rhs) const {
    Real f[4], next[4];
    // A central numerical Jacobian keeps the metric and magnetic derivatives
    // consistent with the native primitive-to-conserved map.
    // Killing energy after rest-mass subtraction can pass through zero
    // while the separate binding, thermal and momentum terms stay finite.
    Real scale_u = D * fmax(fabs(ks), fabs(x[0]));
    for (int a = 0; a < 4; ++a) scale_u = fmax(scale_u, fabs(input[a]));
    Real tol = fmax(2.e-12 * fmax(fabs(input[0]), 1.e-7 * D),
                    16. * std::numeric_limits<Real>::epsilon() * scale_u);
    for (int iter = 0; iter < 16; ++iter) {
      Real err = Residual(x, f, dir, weight, rhs, false);
      if (err <= tol) return Residual(x, out, dir, weight, rhs, true) <= tol;
      Real mat[4][5];
      for (int col = 0; col < 4; ++col) {
        Real v = x[col], h = 2.e-6 * fmax(fabs(v), col == 0 ? 1.e-10 : .01);
        Real plus[4], minus[4];
        x[col] = v + h;
        Residual(x, plus, dir, weight, rhs, false);
        x[col] = v - h;
        Residual(x, minus, dir, weight, rhs, false);
        x[col] = v;
        for (int a = 0; a < 4; ++a) mat[a][col] = (plus[a] - minus[a]) / (2. * h);
      }
      for (int a = 0; a < 4; ++a) mat[a][4] = f[a];
      for (int a = 0; a < 4; ++a) {
        int pivot = a;
        for (int b = a + 1; b < 4; ++b) {
          if (fabs(mat[b][a]) > fabs(mat[pivot][a])) pivot = b;
        }
        if (!(fabs(mat[pivot][a]) > 1.e-30)) return false;
        for (int b = a; b < 5; ++b) {
          Real t = mat[a][b];
          mat[a][b] = mat[pivot][b];
          mat[pivot][b] = t;
        }
        Real inv = 1. / mat[a][a];
        for (int b = a; b < 5; ++b) mat[a][b] *= inv;
        for (int b = 0; b < 4; ++b) {
          if (b == a) continue;
          Real factor = mat[b][a];
          for (int c = a; c < 5; ++c) mat[b][c] -= factor * mat[a][c];
        }
      }
      Real scale = 1.;
      for (int ls = 0;; ++ls) {
        if (ls == 20) return false;
        for (int a = 0; a < 4; ++a) next[a] = x[a] - scale * mat[a][4];
        if (next[0] > 0. && Residual(next, f, dir, weight, rhs, false) < err) break;
        scale *= .5;
      }
      for (int a = 0; a < 4; ++a) x[a] = next[a];
    }
    return false;
  }
};

}  // namespace

void ImplicitTransport::ExchangeMaterial(Pass step) {
  const auto b = pack->pmesh->mb_indcs;
  const int nb = pack->nmb_thispack, nr = rad.prgeo->nangles;
  const bool first = step.first, last = step.last, magnetic = rad.is_mhd_enabled;
  const int stage = step.stage;
  const Real dt = step.dt, restore = step.restore, relax = relaxation;
  const Real ka = rad.kappa_a, ss = rad.kappa_s, ar = rad.arad;
  const auto *co = pack->pcoord;
  const bool cut = co->coord_data.bh_excise, flat = co->coord_data.is_minkowski;
  const Real spin = co->coord_data.bh_spin;
  auto mask = co->excision_floor;
  auto size = pack->pmb->mb_size.d_view;
  auto tet = rad.tet_c, cov = rad.tetcov_c, trans = rad.norm_to_tet;
  auto dir = rad.nh_c.d_view;
  auto weights = rad.prgeo->solid_angles.d_view;
  auto rhs = trial, stored = gas_input, audit = aux;
  const bool skip_inner = hybrid.enabled && !first && !last;
  DvceArray5D<Real> gas, w;
  DvceArray4D<Real> bx, by, bz;
  Real gam;
  if (magnetic) {
    auto *mhd = pack->pmhd;
    gas = mhd->u0;
    w = mhd->w0;
    gam = mhd->peos->eos_data.gamma;
    bx = mhd->b0.x1f;
    by = mhd->b0.x2f;
    bz = mhd->b0.x3f;
  } else {
    auto *hyd = pack->phydro;
    gas = hyd->u0;
    w = hyd->w0;
    gam = hyd->peos->eos_data.gamma;
  }

  par_for(
      "implicit_material", DevExeSpace(), 0, nb - 1, b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        if (cut && mask(m, k, j, i)) return;
        if (skip_inner && audit(m, Region, k, j, i) < 0.) return;
        Cell c;
        c.m = m;
        c.k = k;
        c.j = j;
        c.i = i;
        c.nr = nr;
        c.gamma = gam;
        c.n0 = tet(m, 0, 0, k, j, i);
        c.dt = dt;
        c.D = gas(m, IDN, k, j, i);
        c.ka = ka;
        c.ss = ss;
        c.ar = ar;
        auto s = size(m);
        Real x1 = CellCenterX(i - b.is, b.nx1, s.x1min, s.x1max);
        Real x2 = CellCenterX(j - b.js, b.nx2, s.x2min, s.x2max);
        Real x3 = CellCenterX(k - b.ks, b.nx3, s.x3min, s.x3max);
        c.ks = ComputeMetricAndKSFactor(x1, x2, x3, flat, spin, c.gl, c.gu);
        c.B[0] = magnetic ? .5 * (bx(m, k, j, i) + bx(m, k, j, i + 1)) : 0.;
        c.B[1] = magnetic ? .5 * (by(m, k, j, i) + by(m, k, j + 1, i)) : 0.;
        c.B[2] = magnetic ? .5 * (bz(m, k, j, i) + bz(m, k + 1, j, i)) : 0.;
        for (int a = 0; a < 4; ++a) {
          for (int v = 0; v < 4; ++v) {
            c.cov[a][v] = cov(m, a, v, k, j, i);
            c.transform[a][v] = trans(m, a, v, k, j, i);
          }
          if (first) {
            Real value = gas(m, a ? a : IEN, k, j, i);
            if (stage == 2) value += restore * stored(m, a + 4, k, j, i);
            stored(m, a, k, j, i) = value;
          }
          c.input[a] = stored(m, a, k, j, i);
        }
        Real guess[4] = {(gam - 1.) * w(m, IEN, k, j, i) / w(m, IDN, k, j, i),
                         w(m, IVX, k, j, i), w(m, IVY, k, j, i), w(m, IVZ, k, j, i)};
        Real out[4] = {};
        if (!c.Solve(guess, out, dir, weights, rhs)) {
          Kokkos::abort("Implicit material exchange failed to converge");
        }
        for (int a = 0; a < 4; ++a) {
          Real &u = gas(m, a ? a : IEN, k, j, i);
          Real old = first ? c.input[a] : u;
          u = old + relax * (out[a] - old);
          if (stage == 1 && last) stored(m, a + 4, k, j, i) = u - c.input[a];
        }
      });
}
}  // namespace radiation
