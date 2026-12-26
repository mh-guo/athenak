// Spatial moment correction and optional directional predictor. See LICENSE.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

#include "globals.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "hydro/hydro.hpp"
#include "eos/eos.hpp"
#include "vet.hpp"

namespace radiation {
VetSolver::VetSolver(ImplicitTransport &solver, ParameterInput *pin)
    : transport(solver),
      rad(solver.rad),
      pack(solver.pack),
      b(pack->pmesh->mb_indcs),
      nb(pack->nmb_thispack),
      limit(pin->GetOrAddInteger("radiation", "vet_limit", 120)),
      cadence(pin->GetOrAddInteger("radiation", "vet_refresh", 1)),
      tolerance(pin->GetOrAddReal("radiation", "vet_tol", 1.e-8)),
      threshold(pin->GetOrAddReal("radiation", "vet_trigger", 0.)),
      isotropic(pin->GetOrAddBoolean("radiation", "vet_isotropic", false)),
      freeze(pin->GetOrAddBoolean("radiation", "vet_freeze", false)),
      sweep(pin->GetOrAddBoolean("radiation", "vet_sweep", false)),
      consistent(pin->GetOrAddBoolean("radiation", "vet_consistent", true)),
      direct(pack->pmesh->strictly_periodic && pack->pmesh->nmb_total == 1),
      flux("vet_face", nb, 4, b.nx3 + 2 * b.ng, b.nx2 + 2 * b.ng, b.nx1 + 2 * b.ng) {
  if (limit < 1 || cadence < 1 || !(threshold >= 0.) || !(tolerance > 0. && tolerance < 1.))
    Kokkos::abort("Invalid VET iteration controls");
  const auto &hybrid = solver.hybrid;
  if (!hybrid.enabled || hybrid.eta >= 0. || pack->pmesh->adaptive || rad.is_mhd_enabled ||
      (hybrid.flat && !pack->pmesh->strictly_periodic) ||
      (!hybrid.flat && hybrid.radius < 3.) || (hybrid.radius > 0. && solver.cfl_factor > 1.))
    Kokkos::abort("VET needs a supported static mesh and a stable explicit region");
  if (sweep &&
      (!direct || !hybrid.flat || hybrid.radius > 0. || hybrid.chi > 0. || rad.rad_source ||
       rad.recon_method != ReconstructionMethod::dc || rad.angular_fluxes))
    Kokkos::abort("Periodic sweep requires one flat DC block without scattering");
  if (freeze && (!hybrid.flat || rad.rad_source))
    Kokkos::abort("Frozen angular shape requires a flat prescribed medium");

  const int nx = b.nx1 + 2 * b.ng, ny = b.nx2 + 2 * b.ng, nz = b.nx3 + 2 * b.ng;
  if (consistent && rad.rad_source && solver.passes > 1)
    Kokkos::realloc(previous_input, nb, 4, nz, ny, nx);
  if (sweep) Kokkos::realloc(angular, 1, rad.prgeo->nangles, nz, ny, nx);
  Kokkos::realloc(tensor, nb, 9, nz, ny, nx);
  Kokkos::realloc(damp, nb, 2, nz, ny, nx);
  for (Field *a : {&source, &solution, &residual, &shadow, &p, &v, &t, &divergence})
    Kokkos::realloc(*a, nb, 4, nz, ny, nx);
  if (!direct) {
    halo = std::make_unique<MeshBoundaryValuesCC>(pack, pin, false);
    halo->InitializeBuffers(4);
    if (pack->pmesh->multilevel)
      Kokkos::realloc(coarse, nb, 4, b.cnx3 + 2 * b.ng, b.cnx2 + 2 * b.ng, b.cnx1 + 2 * b.ng);
  }
}

void VetSolver::Monitor(Field audit) {
  auto ind = b;
  Real largest = 0.;
  Kokkos::parallel_reduce(
      "vet_trigger", Kokkos::RangePolicy<DevExeSpace>(0, nb * b.nx1 * b.nx2 * b.nx3),
      KOKKOS_LAMBDA(int q, Real &peak) {
        int i = ind.is + q % ind.nx1;
        q /= ind.nx1;
        int j = ind.js + q % ind.nx2;
        q /= ind.nx2;
        int k = ind.ks + q % ind.nx3;
        q /= ind.nx3;
        peak = fmax(peak, audit(q, ImplicitTransport::Defect, k, j, i));
      },
      Kokkos::Max<Real>(largest));
#if MPI_PARALLEL_ENABLED
  if (global_variable::nranks > 1)
    MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  invalidate = largest > threshold;
}

void VetSolver::Check(TaskStatus result) {
  if (result != TaskStatus::complete) Kokkos::abort("VET exchange failed");
}

void VetSolver::Variables(Field &x) {
  bool smr = pack->pmesh->multilevel;
  if (smr) pack->pmesh->pmr->RestrictCC(x, coarse);
  Check(halo->InitRecv(4));
  if (smr) Check(halo->InitFluxRecv(4));
  Check(halo->PackAndSendCC(x, coarse));
  TaskStatus state;
  do {
    state = halo->RecvAndUnpackCC(x, coarse);
  } while (state == TaskStatus::incomplete);
  Check(state);
  if (smr) halo->ProlongateCC(x, coarse, false, true);
  Check(halo->ClearSend());
  Check(halo->ClearRecv());
}

// H = <n_i n_j U>/<U>. In a curved exterior U is the native
// Killing-energy-weighted ordinate. The face tetrad maps n to n^d.
// The cell time factor is applied before averaging left and right.
void VetSolver::Apply(Field x, Field y, Real dt) {
  ++applications;
  bool single = direct;
  if (!single) Variables(x);
  auto ind = b;
  auto hy = transport.hybrid;
  auto sizes = pack->pmb->mb_size.d_view;
  auto bc = pack->pmb->mb_bcs.d_view;
  auto h = tensor, d = damp;
  auto time = rad.tet_c;
  bool split = transport.split;
  auto matter = split ? pack->phydro->w0 : Field();
  Real opacity = split ? rad.kappa_a + rad.kappa_s : 0.;
  bool periodic = pack->pmesh->strictly_periodic;
  auto fx = flux.x1f, fy = flux.x2f, fz = flux.x3f;
  for (int axis = 1; axis <= 3; ++axis) {
    auto face = axis == 1 ? fx : axis == 2 ? fy : fz;
    auto e = axis == 1 ? rad.tet_d1_x1f : axis == 2 ? rad.tet_d2_x2f : rad.tet_d3_x3f;
    par_for(
        "vet_current", DevExeSpace(), 0, nb - 1, b.ks, b.ke + (axis == 3), b.js,
        b.je + (axis == 2), b.is, b.ie + (axis == 1),
        KOKKOS_LAMBDA(int m, int k, int j, int i) {
          const auto &s = sizes(m);
          int off = axis == 1 ? i - ind.is : axis == 2 ? j - ind.js : k - ind.ks;
          int len = axis == 1 ? ind.nx1 : axis == 2 ? ind.nx2 : ind.nx3;
          bool boundary =
              !periodic && ((off == 0 && bc(m, 2 * axis - 2) == BoundaryFlag::user) ||
                            (off == len && bc(m, 2 * axis - 1) == BoundaryFlag::user));
          Real loc = hy.location(s, i - ind.is, j - ind.js, k - ind.ks, axis);
          Real width = axis == 1 ? s.dx1 : axis == 2 ? s.dx2 : s.dx3;
          // The kinetic buffer and physical boundaries use the shared
          // directional flux from the current outer iteration, unchanged.
          if (boundary || (hy.radius > 0. && loc < hy.radius + width)) {
            for (int a = 0; a < 4; ++a) face(m, a, k, j, i) = 0.;
            return;
          }
          Real speed[4] = {0., 1., 0., 0.};
          if (hy.flat) {
            speed[1] = 0.;
            speed[axis] = 1.;
          } else {
            for (int l = 0; l < 4; ++l) speed[l] = e(m, l, k, j, i);
          }
          Real depth = hy.FaceDepth(loc, width, s.dx1, axis);
          if (split) {
            int l = i - (axis == 1), r = j - (axis == 2), q = k - (axis == 3);
            depth =
                10. * width * opacity * (matter(m, IDN, k, j, i) + matter(m, IDN, q, r, l));
          }
          Real nu = .5 / sqrt(1. + depth * depth);
          Real val[4] = {};
          for (int side = 0; side < 2; ++side) {
            int shift = side - 1;
            if (single && off + shift < 0) shift += len;
            if (single && off + shift >= len) shift -= len;
            int ii = i + (axis == 1) * shift, jj = j + (axis == 2) * shift,
                kk = k + (axis == 3) * shift;
            Real inv = hy.flat ? 1. : 1. / time(m, 0, 0, kk, jj, ii);
            Real z[4];
            for (int a = 0; a < 4; ++a) z[a] = inv * x(m, a, kk, jj, ii);
            for (int a = 0; a < 4; ++a) {
              Real u = (speed[0] + (side ? -nu : nu)) * z[a];
              for (int l = 1; l < 4; ++l)
                u += speed[l] * (a ? h(m, 3 * (a - 1) + l - 1, kk, jj, ii) * z[0] : z[l]);
              val[a] += .5 * u;
            }
          }
          for (int a = 0; a < 4; ++a) face(m, a, k, j, i) = val[a];
        });
  }
  if (pack->pmesh->multilevel) {
    Check(halo->PackAndSendFluxCC(flux));
    TaskStatus state;
    do {
      state = halo->RecvAndUnpackFluxCC(flux);
    } while (state == TaskStatus::incomplete);
    Check(state);
    Check(halo->ClearFluxSend());
    Check(halo->ClearFluxRecv());
  }
  auto div = divergence;
  par_for(
      "vet_divergence", DevExeSpace(), 0, nb - 1, 0, 3, b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int m, int a, int k, int j, int i) {
        auto s = sizes(m);
        Real u = dt * ((fx(m, a, k, j, i + 1) - fx(m, a, k, j, i)) / s.dx1 +
                       (fy(m, a, k, j + 1, i) - fy(m, a, k, j, i)) / s.dx2 +
                       (fz(m, a, k + 1, j, i) - fz(m, a, k, j, i)) / s.dx3);
        div(m, a, k, j, i) = u;
        y(m, a, k, j, i) = x(m, a, k, j, i) + d(m, a != 0, k, j, i) * u;
      });
}

Real VetSolver::Dot(Field a, Field c) {
  Real sum = 0.;
  auto ind = b;
  Kokkos::parallel_reduce(
      "vet_dot", Kokkos::RangePolicy<DevExeSpace>(0, nb * 4 * b.nx1 * b.nx2 * b.nx3),
      KOKKOS_LAMBDA(int q, Real &total) {
        int i = ind.is + q % ind.nx1;
        q /= ind.nx1;
        int j = ind.js + q % ind.nx2;
        q /= ind.nx2;
        int k = ind.ks + q % ind.nx3;
        q /= ind.nx3;
        total += a(q / 4, q % 4, k, j, i) * c(q / 4, q % 4, k, j, i);
      },
      sum);
#if MPI_PARALLEL_ENABLED
  if (global_variable::nranks > 1)
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return sum;
}

void VetSolver::Combine(Field out, Real alpha, Field x, Real beta, Field y) {
  par_for(
      "vet_axpy", DevExeSpace(), 0, nb - 1, 0, 3, b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int m, int a, int k, int j, int i) {
        out(m, a, k, j, i) = alpha * x(m, a, k, j, i) + beta * y(m, a, k, j, i);
      });
}

// Left-preconditioned BiCGStab. Re-evaluate the true residual at
// convergence and commit a face divergence even for inexact solves.
void VetSolver::Solve(Real dt) {
  ++solves;
  const Real norm = Dot(source, source);
  if (!std::isfinite(norm)) Kokkos::abort("Nonfinite VET source");
  if (norm == 0.) {
    Kokkos::deep_copy(DevExeSpace(), divergence, 0.);
    return;
  }
  const Real goal = norm * tolerance * tolerance;
  Kokkos::deep_copy(DevExeSpace(), solution, 0.);
  Kokkos::deep_copy(DevExeSpace(), residual, source);
  Real rho = norm, old = norm, alpha = 1., omega = 1.;
  bool start = true;
  for (int it = 1; it <= limit; ++it) {
    if (start) {
      Kokkos::deep_copy(DevExeSpace(), shadow, residual);
      Kokkos::deep_copy(DevExeSpace(), p, residual);
      rho = Dot(shadow, residual);
      start = false;
    } else {
      rho = Dot(shadow, residual);
      if (rho == 0.) {
        start = true;
        continue;
      }
      Real beta = (rho / old) * (alpha / omega);
      Combine(p, 1., p, -omega, v);
      Combine(p, 1., residual, beta, p);
    }
    Apply(p, v, dt);
    Real divisor = Dot(shadow, v);
    if (divisor == 0.) {
      start = true;
      continue;
    }
    alpha = rho / divisor;
    Combine(solution, 1., solution, alpha, p);
    Combine(residual, 1., residual, -alpha, v);
    Real err = Dot(residual, residual);
    if (err > goal) {
      Apply(residual, t, dt);
      Real denom = Dot(t, t);
      if (denom == 0.) {
        start = true;
        continue;
      }
      omega = Dot(t, residual) / denom;
      if (omega == 0.) {
        start = true;
        continue;
      }
      Combine(solution, 1., solution, omega, residual);
      Combine(residual, 1., residual, -omega, t);
      err = Dot(residual, residual);
    }
    old = rho;
    if (err <= goal || it == limit || it % 40 == 0) {
      Apply(solution, t, dt);
      Combine(residual, 1., source, -1., t);
      err = Dot(residual, residual);
      if (err <= goal) {
        worst = std::max(worst, sqrt(err / norm));
        max_iter = std::max(max_iter, it);
        return;
      }
      start = true;
    }
  }
  Kokkos::abort("VET failed the independently recomputed residual test");
}

// Factorized upwind predictor for a single periodic DC block. Each line
// solves (1+a)y_i-a*y_up=b_i, including the periodic return coefficient.
// Recompute the unsplit residual, so factorization is only a predictor.
void VetSolver::Sweep(Real dt) {
  auto u = rad.i0, a = transport.trial, z = angular;
  auto dir = rad.nh_c.d_view;
  int nr = rad.prgeo->nangles;
  auto s = pack->pmesh->mesh_size;
  auto ind = b;
  Real sink = transport.hybrid.absorber;
  par_for(
      "vet_angular_defect", DevExeSpace(), 0, nr - 1, b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int n, int k, int j, int i) {
        Real x = s.x1min + (i - ind.is + .5) * s.dx1;
        Real y = s.x2min + (j - ind.js + .5) * s.dx2;
        Real r = s.x3min + (k - ind.ks + .5) * s.dx3;
        Real tau = HybridTransport::InAbsorber(x, y, r) ? dt * sink : 0.;
        z(0, n, k, j, i) = a(0, n, k, j, i) / (1. + tau) - u(0, n, k, j, i);
      });
  for (int axis = 1; axis <= 3; ++axis) {
    int len = axis == 1 ? b.nx1 : axis == 2 ? b.nx2 : b.nx3;
    int nlines = b.nx1 * b.nx2 * b.nx3 / len;
    Real h = dt / (axis == 1 ? s.dx1 : axis == 2 ? s.dx2 : s.dx3);
    par_for(
        "vet_periodic_sweep", DevExeSpace(), 0, nr - 1, 0, nlines - 1,
        KOKKOS_LAMBDA(int n, int line) {
          int stride = axis == 1 ? ind.nx2 : ind.nx1;
          int x = ind.is + (axis == 1 ? 0 : line % stride);
          int y = ind.js + (axis == 2 ? 0 : axis == 1 ? line % stride : line / stride);
          int r = ind.ks + (axis == 3 ? 0 : line / stride);
          Real f = 1. / (1. + h * fabs(dir(n, axis))), g = 1. - f;
          Real last = 0., gain = 1.;
          for (int cycle = 0; cycle < 2; ++cycle) {
            for (int q = 0; q < len; ++q) {
              int l = dir(n, axis) > 0 ? q : len - 1 - q;
              Real &val =
                  z(0, n, r + (axis == 3) * l, y + (axis == 2) * l, x + (axis == 1) * l);
              last = f * val + g * last;
              if (cycle == 1)
                val = last;
              else
                gain *= g;
            }
            if (cycle == 0) last /= 1. - gain;
          }
        });
  }
  par_for(
      "vet_angular_predictor", DevExeSpace(), 0, nr - 1, b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int n, int k, int j, int i) {
        Real val = z(0, n, k, j, i);
        Real diff = 0.;
        for (int axis = 1; axis <= 3; ++axis) {
          int start = axis == 1 ? ind.is : axis == 2 ? ind.js : ind.ks;
          int len = axis == 1 ? ind.nx1 : axis == 2 ? ind.nx2 : ind.nx3;
          int l = axis == 1 ? i : axis == 2 ? j : k;
          int shift = dir(n, axis) > 0. ? -1 : 1;
          if (l + shift < start) shift += len;
          if (l + shift >= start + len) shift -= len;
          Real up = z(0, n, k + (axis == 3) * shift, j + (axis == 2) * shift,
                      i + (axis == 1) * shift);
          diff += fabs(dir(n, axis)) * (val - up) /
                  (axis == 1   ? s.dx1
                   : axis == 2 ? s.dx2
                               : s.dx3);
        }
        u(0, n, k, j, i) += val;
        a(0, n, k, j, i) -= dt * diff;
      });
}

void VetSolver::Advance(Real dt, int stage, int pass) {
  if (sweep) Sweep(dt);
  UpdateTensor(stage, pass);
  FormSource(dt, stage, pass);
  Solve(dt);
  Lift(pass);
}

void VetSolver::UpdateTensor(int stage, int pass) {
  auto dir = rad.nh_c.d_view;
  auto weight = rad.prgeo->solid_angles.d_view;
  int nr = rad.prgeo->nangles;
  auto u = rad.i0, h = tensor;
  bool fixed = isotropic;
  // Refresh on the first stage of selected steps or on every outer
  // iteration at cadence one. No angular operations inside Solve().
  if (refreshes == 0 ||
      (!fixed && (cadence == 1 || invalidate ||
                  (stage == 1 && pass == 0 && pack->pmesh->ncycle % cadence == 0)))) {
    ++refreshes;
    par_for(
        "vet_shape", DevExeSpace(), 0, nb - 1, b.ks - 1, b.ke + 1, b.js - 1, b.je + 1,
        b.is - 1, b.ie + 1, KOKKOS_LAMBDA(int m, int k, int j, int i) {
          Real e = 0., second[9] = {};
          if (!fixed)
            for (int n = 0; n < nr; ++n) {
              Real q = -weight(n) * u(m, n, k, j, i);
              e += q;
              for (int l = 0; l < 3; ++l)
                for (int r = 0; r < 3; ++r)
                  second[3 * l + r] += q * dir(n, 1 + l) * dir(n, 1 + r);
            }
          for (int l = 0; l < 9; ++l)
            h(m, l, k, j, i) = e > 1.e-30 ? second[l] / e : (l % 4 == 0 ? 1. / 3. : 0.);
        });
  }
}

void VetSolver::FormSource(Real dt, int stage, int pass) {
  auto hy = transport.hybrid;
  auto dir = rad.nh_c.d_view;
  auto weight = rad.prgeo->solid_angles.d_view;
  int nr = rad.prgeo->nangles;
  auto u = rad.i0, a = transport.trial, audit = transport.aux;
  auto sizes = pack->pmb->mb_size.d_view;
  auto d = damp, rhs = source, previous = previous_input;
  const bool reuse = previous.is_allocated() && pass > 0;
  auto ind = b;
  // A static, linearized source response estimates the coupled flux
  // correction in the flat limit. Only the native local Newton solve
  // commits material exchange, with an equal and opposite gas impulse.
  bool feedback = hy.flat && rad.rad_source;
  auto matter = feedback ? pack->phydro->w0 : Field();
  Real gamma = feedback ? pack->phydro->peos->eos_data.gamma : 0.;
  Real ka = feedback ? rad.kappa_a : 0., ks = feedback ? rad.kappa_s : 0.;
  Real ar = feedback ? rad.arad : 0.;
  par_for(
      "vet_source", DevExeSpace(), 0, nb - 1, b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        auto s = sizes(m);
        Real x = s.x1min + (i - ind.is + .5) * s.dx1;
        Real y = s.x2min + (j - ind.js + .5) * s.dx2;
        Real z = s.x3min + (k - ind.ks + .5) * s.dx3;
        Real radius = hy.distance(x, y, z);
        Real scat = hy.Scattering(radius);
        Real absorb = HybridTransport::InAbsorber(x, y, z) ? hy.absorber : 0.;
        Real width = fmax(s.dx1, fmax(s.dx2, s.dx3));
        if (stage == 1 && pass == 0) audit(m, ImplicitTransport::Defect, k, j, i) = 0.;
        audit(m, ImplicitTransport::Region, k, j, i) =
            radius + .5 * width < hy.radius
                ? -1.
                : (hy.radius > 0. && radius < hy.radius + width ? 1. : 0.);
        Real q[4] = {}, change[4] = {};
        for (int n = 0; n < nr; ++n) {
          Real old = u(m, n, k, j, i);
          Real delta = a(m, n, k, j, i) - old;
          for (int l = 0; l < 4; ++l) {
            Real w = weight(n) * dir(n, l) / (4. * M_PI);
            q[l] += w * old;
            change[l] += w * delta;
          }
        }
        Real emission = 0., drag = 0.;
        if (feedback) {
          Real rho = matter(m, IDN, k, j, i);
          Real temp = (gamma - 1.) * matter(m, IEN, k, j, i) / rho;
          Real beta = 4. * ar * temp * temp * temp * (gamma - 1.) / rho;
          absorb = ka * rho / (1. + dt * ka * rho * beta);
          scat = (ka + ks) * rho - absorb;
          emission = -ar * SQR(SQR(temp)) / (4. * M_PI);
          drag = (4. / 3.) * q[0];
        }
        for (int l = 0; l < 4; ++l) {
          Real depth = dt * (absorb + (l ? scat : 0.));
          Real target = l ? (feedback ? drag * matter(m, l, k, j, i) : 0.) : emission;
          if (l < 2) d(m, l, k, j, i) = 1. / (1. + depth);
          // At a coupled fixed point, the pre-source trial differs from
          // the accepted field by the material impulse. Subtract the last
          // pre-source input so a converged angular update has zero defect.
          Real defect = reuse ? change[l] + q[l] - previous(m, l, k, j, i)
                              : change[l] - depth * (q[l] - target);
          rhs(m, l, k, j, i) = defect / (1. + depth);
        }
      });
}

void VetSolver::Lift(int pass) {
  auto dir = rad.nh_c.d_view;
  auto weight = rad.prgeo->solid_angles.d_view;
  int nr = rad.prgeo->nangles;
  auto u = rad.i0, a = transport.trial, audit = transport.aux;
  auto div = divergence, previous = previous_input;
  const bool lock = freeze;
  const bool save = previous.is_allocated() && pass + 1 < transport.passes;
  par_for(
      "vet_lift", DevExeSpace(), 0, nb - 1, b.ks, b.ke, b.js, b.je, b.is, b.ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        Real shape[4] = {}, defect[4] = {}, saved[4] = {};
        if (lock && audit(m, ImplicitTransport::Region, k, j, i) == 0.) {
          for (int n = 0; n < nr; ++n)
            for (int l = 0; l < 4; ++l) {
              Real w = weight(n) * dir(n, l) / (4. * M_PI);
              shape[l] += w * u(m, n, k, j, i);
              defect[l] += w * a(m, n, k, j, i);
            }
        }
        bool replace = lock && shape[0] < -1.e-30;
        Real scale = replace ? (defect[0] - div(m, 0, k, j, i)) / shape[0] : 0.;
        for (int n = 0; n < nr; ++n) {
          Real val =
              replace ? scale * u(m, n, k, j, i) : a(m, n, k, j, i) - div(m, 0, k, j, i);
          for (int l = 1; l < 4; ++l)
            val += 3. * dir(n, l) * (defect[l] - scale * shape[l] - div(m, l, k, j, i));
          a(m, n, k, j, i) = val;
          if (save)
            for (int l = 0; l < 4; ++l) saved[l] += weight(n) * dir(n, l) * val / (4. * M_PI);
        }
        if (save)
          for (int l = 0; l < 4; ++l) previous(m, l, k, j, i) = saved[l];
      });
}

void VetSolver::Report() const {
  if (global_variable::my_rank == 0)
    std::cout << "VET " << solves << " " << applications << " " << refreshes << " "
              << max_iter << " " << std::setprecision(17) << worst << std::endl;
}
}  // namespace radiation
