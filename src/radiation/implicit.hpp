#ifndef RADIATION_IMPLICIT_HPP_
#define RADIATION_IMPLICIT_HPP_
// Optional native-mesh angular transport. See LICENSE for terms.
#include <memory>

#include "mesh/mesh.hpp"
#include "radiation.hpp"
#include "hybrid_transport.hpp"

namespace radiation {
class VetSolver;

struct StageDiagnostics {
  Real last_change = 0., peak_change = 0., minimum_ray = 1.e99;
};

class ImplicitTransport {
 public:
  ImplicitTransport(Radiation &rad, MeshBlockPack *pack, ParameterInput *pin, int passes);
  ~ImplicitTransport();
  TaskStatus Advance(Driver *driver, int stage);
  void ReportVet() const;

  // Shared with the native flux, timestep and test diagnostics.
  const int passes;
  int moment_passes;
  Real cfl_factor;
  bool split;
  HybridTransport hybrid;
  StageDiagnostics diagnostics;
  enum AuxIndex { Change, Minimum, Region, Defect, Absorbed };
  DvceArray5D<Real> aux;
  void (*slab_step)(Mesh *) = nullptr;  // Single-block host control only.

 private:
  friend class VetSolver;
  Radiation &rad;
  MeshBlockPack *pack;
  bool audit_enabled;
  Real relaxation, moment_depth;
  DvceArray5D<Real> trial, gas_input;
  DvceArray2D<Real> projected, corrected;  // Periodic one-block control only.
  std::unique_ptr<VetSolver> vet;

  struct Pass {
    int stage, index;
    bool first, last;
    Real dt, ratio, restore;
  };
  void ConfigureHybrid(ParameterInput *pin, bool use_vet);
  void BuildTrial(Pass step);
  void ExchangeMaterial(Pass step);
  void ApplyHybrid(Pass step);
  void ProjectPeriodic(Real dt);
  void Accept(Pass step);
  void RefreshFluxes(Driver *driver, int stage);
  void Audit();
};

}  // namespace radiation
#endif  // RADIATION_IMPLICIT_HPP_
