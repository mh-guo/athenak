// Validate optional integrations before allocating the stage workspace.
// See LICENSE for terms.
#include <algorithm>
#include <cmath>

#include "implicit.hpp"
#include "coordinates/coordinates.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "vet.hpp"

namespace radiation {
ImplicitTransport::ImplicitTransport(Radiation &radiation, MeshBlockPack *pp,
                                     ParameterInput *pin, int count)
    : passes(count), rad(radiation), pack(pp) {
  auto *pm = pack->pmesh;
  const auto &b = pm->mb_indcs;
  const bool flat = pack->pcoord->coord_data.is_minkowski;
  cfl_factor = pin->GetOrAddReal("radiation", "implicit_cfl_factor", 1.);
  relaxation = pin->GetOrAddReal("radiation", "implicit_relax", 1.);
  audit_enabled = pin->GetOrAddBoolean("radiation", "implicit_audit", false);
  split = pin->GetOrAddBoolean("radiation", "implicit_split", false);
  moment_passes = pin->GetOrAddInteger("radiation", "moment_passes", 0);
  moment_depth = pin->GetOrAddReal("radiation", "moment_depth", 0.);

  if (passes < 1 || !(cfl_factor > 0.) || !std::isfinite(cfl_factor) ||
      !(relaxation > 0. && relaxation <= 1.) || moment_passes < 0)
    Kokkos::abort("Invalid implicit pass count, CFL factor or relaxation");
  if (rad.fixed_medium || pin->GetOrAddString("time", "integrator", "rk2") != "rk2" ||
      rad.psrc || pin->GetOrAddBoolean("problem", "user_srcs", false))
    Kokkos::abort("Implicit radiation requires rk2 without fixed_transport or extra sources");
  if (split &&
      (!rad.rad_source || !flat || rad.recon_method != ReconstructionMethod::plm || b.ng < 2))
    Kokkos::abort("Implicit split requires flat coupled PLM with at least two ghosts");
  if (rad.rad_source &&
      (rad.are_units_enabled || rad.power_opacity || rad.is_compton_enabled ||
       !rad.affect_fluid || rad.fixed_fluid || rad.kappa_p != 0. || rad.kappa_s < 0. ||
       rad.kappa_a < 0. || rad.arad < 0.))
    Kokkos::abort("Implicit exchange requires two-way coupling with constant grey opacities");
  if (moment_passes && (pm->multilevel || !pm->strictly_periodic || !flat ||
                        pack->nmb_thispack != 1 || pm->nmb_total != 1 || moment_depth < 0.))
    Kokkos::abort("moment_passes requires one flat periodic block and nonnegative depth");

  const bool use_vet = pin->GetOrAddBoolean("radiation", "vet", false);
  hybrid.enabled = pin->GetOrAddBoolean("radiation", "hybrid_transport", false);
  if (hybrid.enabled) ConfigureHybrid(pin, use_vet);
  if (use_vet) vet = std::make_unique<VetSolver>(*this, pin);

  const int nb = std::max(pack->nmb_thispack, pm->nmb_maxperrank);
  const int nx = b.nx1 + 2 * b.ng;
  const int ny = b.nx2 > 1 ? b.nx2 + 2 * b.ng : 1;
  const int nz = b.nx3 > 1 ? b.nx3 + 2 * b.ng : 1;
  const int nr = rad.prgeo->nangles;
  Kokkos::realloc(trial, nb, nr, nz, ny, nx);
  if (rad.rad_source) Kokkos::realloc(gas_input, nb, 8, nz, ny, nx);
  if (audit_enabled || hybrid.enabled) {
    const int fields = !hybrid.enabled        ? Minimum + 1
                       : hybrid.absorber > 0. ? Absorbed + 1
                                              : Defect + 1;
    Kokkos::realloc(aux, nb, fields, nz, ny, nx);
  }
  if (hybrid.radius > 0.) {
    const int slots = HybridTransport::SpatialSlots + (rad.angular_fluxes ? 1 : 0);
    Kokkos::realloc(hybrid.frozen, nb, slots, nr, nz, ny, nx);
  }
  if (hybrid.eta >= 0.) Kokkos::realloc(hybrid.shape, nb, nr, nz, ny, nx);
  if (moment_passes) {
    const int cells = b.nx1 * b.nx2 * b.nx3;
    Kokkos::realloc(projected, 4, cells);
    Kokkos::realloc(corrected, 4, cells);
  }
}

ImplicitTransport::~ImplicitTransport() = default;

void ImplicitTransport::ConfigureHybrid(ParameterInput *pin, bool use_vet) {
  auto *pm = pack->pmesh;
  hybrid.flat = pack->pcoord->coord_data.is_minkowski;
  hybrid.radius = pin->GetReal("radiation", "hybrid_radius");
  hybrid.predictors = pin->GetOrAddInteger("radiation", "hybrid_predictors", 1);
  hybrid.eta = pin->GetReal("radiation", "hybrid_eta");
  hybrid.chi = pin->GetOrAddReal("radiation", "hybrid_chi", 0.);
  hybrid.uniform = pin->GetOrAddBoolean("radiation", "vet_uniform", false);
  hybrid.absorber = pin->GetOrAddReal("radiation", "hybrid_absorber", 0.);

  const bool explicit_box =
      hybrid.flat && hybrid.radius > .5 && hybrid.eta < 0. && !rad.rad_source;
  if (!pm->three_d || moment_passes || relaxation != 1. || hybrid.predictors < 1 ||
      (!use_vet && !explicit_box && hybrid.predictors >= passes) || hybrid.radius < 0. ||
      hybrid.chi < 0. || hybrid.absorber < 0. ||
      !std::isfinite(hybrid.radius + hybrid.eta + hybrid.chi + hybrid.absorber))
    Kokkos::abort("Invalid three-dimensional hybrid configuration");
  if (hybrid.absorber > 0. &&
      (rad.rad_source || !hybrid.flat || hybrid.chi > 0. || pm->adaptive))
    Kokkos::abort("The prescribed absorber requires a flat static mesh without scattering");
  if (hybrid.chi > 0. &&
      (rad.rad_source || !hybrid.flat || rad.recon_method != ReconstructionMethod::dc))
    Kokkos::abort("Prescribed scattering requires flat donor-cell transport without gas");
}
}  // namespace radiation
