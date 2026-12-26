// Angular SDIRK stages on the native mesh. See LICENSE for terms.
#include <algorithm>
#include <cmath>

#include "implicit.hpp"
#include "driver/driver.hpp"
#include "coordinates/coordinates.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "vet.hpp"

namespace radiation {
TaskStatus ImplicitTransport::Advance(Driver *driver, int stage) {
  auto *pm = pack->pmesh;
  if (slab_step) {
    // The slab study advances both stages atomically, including retries.
    if (stage == 2) slab_step(pm);
    return TaskStatus::complete;
  }
  if (pack->nmb_thispack != pm->nmb_thisrank)
    Kokkos::abort("Implicit radiation needs one pack per rank");

  const Real g = 1. - 1. / sqrt(2.), ratio = (1. - g) / g;
  const Real dt = g * pm->dt, restore = ratio - driver->gam0[1];
  // First spatial fluxes and coarse-face sums arrive through the native task graph.
  for (int pass = 0; pass < passes; ++pass) {
    const Pass step{stage, pass, pass == 0, pass + 1 == passes, dt, ratio, restore};
    BuildTrial(step);
    if (vet) vet->Advance(step.dt, stage, pass);
    if (rad.rad_source) ExchangeMaterial(step);
    // The VET solve handles region tagging. Only prescribed test sources
    // or the older angular projection require the additional cell kernel.
    if (hybrid.enabled && (!vet || hybrid.chi > 0. || hybrid.absorber > 0.))
      ApplyHybrid(step);
    if (moment_passes) ProjectPeriodic(step.dt);
    Accept(step);
    if (!step.last) RefreshFluxes(driver, stage);
  }
  if (audit_enabled) Audit();
  return TaskStatus::complete;
}

void ImplicitTransport::BuildTrial(Pass step) {
  auto *pm = pack->pmesh;
  auto b = pm->mb_indcs;
  const int nb = pack->nmb_thispack, nr = rad.prgeo->nangles;
  const bool y = pm->multi_d, z = pm->three_d, angular = rad.angular_fluxes;
  auto size = pack->pmb->mb_size.d_view;
  auto rays = rad.i0, base = rad.i1, rhs = trial;
  auto fx = rad.iflx.x1f, fy = rad.iflx.x2f, fz = rad.iflx.x3f, da = rad.divfa;
  par_for(
      "angular_trial", DevExeSpace(), 0, nb - 1, 0, nr - 1, b.ks, b.ke, b.js, b.je, b.is,
      b.ie, KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
        Real &a = base(m, n, k, j, i);
        if (step.stage == 2 && step.first) a += step.ratio * (rays(m, n, k, j, i) - a);
        Real div = (fx(m, n, k, j, i + 1) - fx(m, n, k, j, i)) / size(m).dx1;
        if (y) div += (fy(m, n, k, j + 1, i) - fy(m, n, k, j, i)) / size(m).dx2;
        if (z) div += (fz(m, n, k + 1, j, i) - fz(m, n, k, j, i)) / size(m).dx3;
        if (angular) div += da(m, n, k, j, i);
        rhs(m, n, k, j, i) = a - step.dt * div;
      });
}

void ImplicitTransport::Accept(Pass step) {
  auto b = pack->pmesh->mb_indcs;
  const int nb = pack->nmb_thispack, nr = rad.prgeo->nangles;
  const bool first = step.first, inspect = step.last && audit_enabled;
  const bool skip_inner = hybrid.enabled && rad.rad_source && !first && !step.last;
  const bool holo = moment_passes > 0, monitor = vet && vet->NeedsMonitor();
  const bool cut = pack->pcoord->coord_data.bh_excise;
  const Real floor = rad.n_0_floor, relax = relaxation;
  auto mask = pack->pcoord->excision_floor;
  auto dir = rad.nh_c.d_view;
  auto tet = rad.tet_c, cov = rad.tetcov_c;
  auto rays = rad.i0, base = rad.i1, rhs = trial, audit = aux;
  auto p = projected, l = corrected;
  par_for(
      "accept_angular", DevExeSpace(), 0, nb - 1, b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        int q = ((k - b.ks) * b.nx2 + j - b.js) * b.nx1 + i - b.is;
        if (skip_inner && audit(m, Region, k, j, i) < 0.) return;
        Real err = 0., low = 1.e99, diff = 0., scale = 1.e-30;
        for (int n = 0; n < nr; ++n) {
          Real &u = rays(m, n, k, j, i);
          Real candidate = rhs(m, n, k, j, i);
          Real previous = u;
          if (holo) {
            candidate += l(0, q) - p(0, q);
            for (int a = 1; a < 4; ++a) candidate += 3. * dir(n, a) * (l(a, q) - p(a, q));
          }
          // The first relaxed update mixes with the stage input. Thus the
          // combined inventory is conserved even at a finite iteration count.
          Real old = first ? base(m, n, k, j, i) : u;
          u = old + relax * (candidate - old);
          if (cut || inspect) {
            Real t = 0.;
            for (int a = 0; a < 4; ++a) t += cov(m, a, 0, k, j, i) * dir(n, a);
            bool removed = cut && (mask(m, k, j, i) || fabs(t) < floor);
            if (removed) u = 0.;
            if (inspect && !removed) {
              err = fmax(err, fabs(rhs(m, n, k, j, i) - previous));
              if (fabs(t) > 1.e-14)
                low = fmin(low, 4. * M_PI * u / (tet(m, 0, 0, k, j, i) * t));
            }
          }
          if (monitor) {
            diff = fmax(diff, fabs(u - previous));
            scale = fmax(scale, fabs(u));
          }
          if (!isfinite(u)) Kokkos::abort("Nonfinite implicit radiation state");
        }
        if (monitor)
          audit(m, Defect, k, j, i) = audit(m, Region, k, j, i) == 0. ? diff / scale : 0.;
        if (inspect) {
          audit(m, Change, k, j, i) = 4. * M_PI * err;
          audit(m, Minimum, k, j, i) = low;
        }
      });
  if (monitor) vet->Monitor(audit);
}

// Close the current communication epoch before posting the next receives.
void ImplicitTransport::RefreshFluxes(Driver *driver, int stage) {
  rad.RestrictI(driver, stage);
  auto finish = [&](TaskStatus (Radiation::*op)(Driver *, int)) {
    TaskStatus state;
    do {
      state = (rad.*op)(driver, stage);
    } while (state == TaskStatus::incomplete);
    if (state != TaskStatus::complete) Kokkos::abort("Radiation exchange failed");
  };
  finish(&Radiation::SendI);
  finish(&Radiation::RecvI);
  finish(&Radiation::Prolongate);
  finish(&Radiation::ApplyPhysicalBCs);
  finish(&Radiation::ClearSend);
  finish(&Radiation::ClearRecv);
  finish(&Radiation::InitRecv);
  finish(&Radiation::CalculateFluxes);
  finish(&Radiation::SendFlux);
  finish(&Radiation::RecvFlux);
}

void ImplicitTransport::Audit() {
  auto b = pack->pmesh->mb_indcs;
  const int nb = pack->nmb_thispack;
  auto &stats = diagnostics;
  auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), aux);
  stats.last_change = 0.;
  for (int m = 0; m < nb; ++m)
    for (int k = b.ks; k <= b.ke; ++k)
      for (int j = b.js; j <= b.je; ++j)
        for (int i = b.is; i <= b.ie; ++i) {
          stats.last_change = std::max(stats.last_change, a(m, Change, k, j, i));
          stats.minimum_ray = std::min(stats.minimum_ray, a(m, Minimum, k, j, i));
        }
  stats.peak_change = std::max(stats.peak_change, stats.last_change);
}

void ImplicitTransport::ReportVet() const {
  if (vet) vet->Report();
}
}  // namespace radiation
