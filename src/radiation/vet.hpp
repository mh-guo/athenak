#ifndef RADIATION_VET_HPP_
#define RADIATION_VET_HPP_
// Matrix-free, four-component spatial response on the native mesh.
// See LICENSE for terms.
#include <memory>

#include "implicit.hpp"

namespace radiation {
class VetSolver {
 public:
  using Field = DvceArray5D<Real>;
  VetSolver(ImplicitTransport &solver, ParameterInput *pin);
  void Advance(Real dt, int stage, int pass);
  bool NeedsMonitor() const { return threshold > 0. && cadence > 1 && !isotropic; }
  void Monitor(Field audit);
  void Report() const;

 private:
  static void Check(TaskStatus result);
  void Variables(Field &x);
  void Apply(Field x, Field y, Real dt);
  Real Dot(Field a, Field c);
  void Combine(Field out, Real alpha, Field x, Real beta, Field y);
  void Solve(Real dt);
  void Sweep(Real dt);

  void UpdateTensor(int stage, int pass);
  void FormSource(Real dt, int stage, int pass);
  void Lift(int pass);

  ImplicitTransport &transport;
  Radiation &rad;
  MeshBlockPack *pack;
  RegionIndcs b;
  int nb, limit, cadence, solves = 0, applications = 0, refreshes = 0, max_iter = 0;
  Real tolerance, threshold, worst = 0.;
  bool invalidate = false;
  bool isotropic, freeze, sweep, consistent, direct;
  Field angular, previous_input;
  std::unique_ptr<MeshBoundaryValuesCC> halo;
  DvceFaceFld5D<Real> flux;
  Field tensor, damp, coarse, source, solution, residual, shadow, p, v, t, divergence;
};
}  // namespace radiation
#endif  // RADIATION_VET_HPP_
