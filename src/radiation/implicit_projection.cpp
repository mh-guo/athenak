// Prescribed media and angular projection controls. See LICENSE for terms.
#include "implicit.hpp"
#include "coordinates/coordinates.hpp"
#include "geodesic-grid/geodesic_grid.hpp"

namespace radiation {
namespace {
// Centered derivative on one periodic block for the low-order correction.
KOKKOS_INLINE_FUNCTION
Real Grad(DvceArray2D<Real> x, int row, int q, int stride, int count) {
  int j = (q / stride) % count;
  int l = q + (j == 0 ? count - 1 : -1) * stride;
  int r = q + (j == count - 1 ? 1 - count : 1) * stride;
  return .5 * (x(row, r) - x(row, l));
}
}  // namespace

// The early periodic correction uses three centered differences on one block.
void ImplicitTransport::ProjectPeriodic(Real dt) {
  auto *pm = pack->pmesh;
  auto b = pm->mb_indcs;
  const int nr = rad.prgeo->nangles;
  auto rays = rad.i0, rhs = trial;
  auto dir = rad.nh_c.d_view;
  auto weights = rad.prgeo->solid_angles.d_view;
  auto p = projected, l = corrected;
  par_for(
      "project_change", DevExeSpace(), b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int k, int j, int i) {
        int q = ((k - b.ks) * b.nx2 + j - b.js) * b.nx1 + i - b.is;
        Real avg[4] = {};
        for (int r = 0; r < nr; ++r) {
          Real diff = rhs(0, r, k, j, i) - rays(0, r, k, j, i);
          for (int a = 0; a < 4; ++a) avg[a] += weights(r) * diff * dir(r, a) / (4. * M_PI);
        }
        for (int a = 0; a < 4; ++a) p(a, q) = avg[a];
        l(0, q) = avg[0];
      });
  const auto &s = pm->mesh_size;
  const Real h1 = dt / s.dx1, h2 = pm->multi_d ? dt / s.dx2 : 0.,
             h3 = pm->three_d ? dt / s.dx3 : 0.;
  int nx = b.nx1, ny = b.nx2, nz = b.nx3, cells = nx * ny * nz;
  Real k = 1. / (3. * (1. + h1 * moment_depth));
  Real omega = 1. / (1. + .5 * k * (h1 * h1 + h2 * h2 + h3 * h3));
  auto x = corrected, m = projected;
  for (int it = 0; it <= moment_passes; ++it) {
    par_for(
        "dipole", DevExeSpace(), 0, cells - 1, KOKKOS_LAMBDA(int q) {
          x(1, q) = m(1, q) - k * h1 * Grad(x, 0, q, 1, nx);
          x(2, q) = m(2, q) - k * h2 * Grad(x, 0, q, nx, ny);
          x(3, q) = m(3, q) - k * h3 * Grad(x, 0, q, nx * ny, nz);
        });
    if (it == moment_passes) break;
    par_for(
        "monopole", DevExeSpace(), 0, cells - 1, KOKKOS_LAMBDA(int q) {
          Real div = h1 * Grad(x, 1, q, 1, nx) + h2 * Grad(x, 2, q, nx, ny) +
                     h3 * Grad(x, 3, q, nx * ny, nz);
          x(0, q) += omega * (m(0, q) - div - x(0, q));
        });
  }
}

// Material exchange has already updated the angular trial. The VET path
// already classified cells and never runs the frozen-shape projection.
void ImplicitTransport::ApplyHybrid(Pass step) {
  const bool moments = static_cast<bool>(vet);
  const bool flat = hybrid.flat, cut = pack->pcoord->coord_data.bh_excise;
  const auto b = pack->pmesh->mb_indcs;
  const int nb = pack->nmb_thispack, nr = rad.prgeo->nangles;
  const int stage = step.stage, pass = step.index;
  const bool first = step.first, last = step.last;
  const Real dt = step.dt, ratio = step.ratio;
  auto size = pack->pmb->mb_size.d_view;
  auto mask = pack->pcoord->excision_floor;
  auto dir = rad.nh_c.d_view;
  auto weights = rad.prgeo->solid_angles.d_view;
  auto cov = rad.tetcov_c;
  auto rhs = trial, audit = aux;
  auto hy = hybrid;
  par_for(
      "hybrid_projection", DevExeSpace(), 0, nb - 1, b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        const auto &s = size(m);
        Real d = hy.location(s, i - b.is, j - b.js, k - b.ks, 0);
        Real width = fmax(s.dx1, fmax(s.dx2, s.dx3));
        Real &kind = audit(m, Region, k, j, i);
        Real &miss = audit(m, Defect, k, j, i);
        if (first && stage == 1) {
          if (!moments) kind = d + .5 * width < hy.radius ? -1. : 0.;
          if (!moments && kind == 0. &&
              (hy.eta < 0. || (hy.radius > 0. && d < hy.radius + width) ||
               (!flat && d < 3.) || (cut && mask(m, k, j, i))))
            kind = 1.;
          miss = 0.;
        }
        if (hy.absorber > 0.) {
          Real x = s.x1min + (i - b.is + .5) * s.dx1;
          Real y = s.x2min + (j - b.js + .5) * s.dx2;
          Real z = s.x3min + (k - b.ks + .5) * s.dx3;
          if (HybridTransport::InAbsorber(x, y, z)) {
            Real absorbed = 0.;
            for (int n = 0; n < nr; ++n) {
              Real &v = rhs(m, n, k, j, i);
              v /= 1. + dt * hy.absorber;
              absorbed -= weights(n) * v;
            }
            if (last)
              audit(m, Absorbed, k, j, i) +=
                  (stage == 1 ? ratio : 1.) * dt * hy.absorber * absorbed;
          }
        }
        if (hy.Scattering(d) > 0.) {
          Real mean = 0.;
          for (int n = 0; n < nr; ++n) mean += weights(n) * rhs(m, n, k, j, i);
          Real gain = dt * hy.chi * mean / (4. * M_PI);
          for (int n = 0; n < nr; ++n) {
            Real &v = rhs(m, n, k, j, i);
            v = (v + gain) / (1. + dt * hy.chi);
          }
        }
        // With two predictor passes the frozen angular shape already
        // contains the second Picard term. The total pass count is fixed.
        if (moments || kind != 0. || pass + 1 < hy.predictors) return;
        bool predict = pass + 1 == hy.predictors;
        Real p0 = 0., p1 = 0., p2 = 0., p3 = 0., scale = 1.e-30;
        Real t0 = cov(m, 0, 0, k, j, i), t1 = cov(m, 1, 0, k, j, i);
        Real t2 = cov(m, 2, 0, k, j, i), t3 = cov(m, 3, 0, k, j, i);
        for (int n = 0; n < nr; ++n) {
          Real t = t0 + t1 * dir(n, 1) + t2 * dir(n, 2) + t3 * dir(n, 3);
          if (fabs(t) < 1.e-10) {
            kind = 2.;
            return;
          }
          Real v = rhs(m, n, k, j, i) / t;
          scale = fmax(scale, fabs(v));
          Real u = weights(n) * v / (4. * M_PI);
          p0 += u;
          p1 += u * dir(n, 1);
          p2 += u * dir(n, 2);
          p3 += u * dir(n, 3);
        }
        if (!(p0 > 1.e-30)) {
          kind = 2.;
          return;
        }
        Real err = 0., low = 0.;
        for (int n = 0; n < nr; ++n) {
          Real t = t0 + t1 * dir(n, 1) + t2 * dir(n, 2) + t3 * dir(n, 3);
          Real f = 3. * (p1 * dir(n, 1) + p2 * dir(n, 2) + p3 * dir(n, 3));
          Real &q = hy.shape(m, n, k, j, i);
          Real v = rhs(m, n, k, j, i) / t;
          if (predict) q = (v - f) / p0;
          Real lifted = q * p0 + f;
          err = fmax(err, fabs(v - lifted));
          low = fmin(low, lifted);
        }
        if (err > hy.eta * scale || low < -1.e-13 * scale) {
          kind = 2.;
          return;
        }
        miss = fmax(miss, err / scale);
        if (predict) return;
        for (int n = 0; n < nr; ++n) {
          Real t = t0 + t1 * dir(n, 1) + t2 * dir(n, 2) + t3 * dir(n, 3);
          Real f = 3. * (p1 * dir(n, 1) + p2 * dir(n, 2) + p3 * dir(n, 3));
          rhs(m, n, k, j, i) = t * (hy.shape(m, n, k, j, i) * p0 + f);
        }
      });
}
}  // namespace radiation
