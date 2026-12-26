#ifndef RADIATION_HYBRID_TRANSPORT_HPP_
#define RADIATION_HYBRID_TRANSPORT_HPP_
// Opt-in common-clock IMEX face partition. See LICENSE for terms.
#include "athena.hpp"

namespace radiation {
struct HybridTransport {
  int predictors = 1;
  bool uniform = false;
  bool enabled = false, flat = false, refresh = false;
  Real radius = 0., eta = -1., chi = 0., absorber = 0.;
  DvceArray6D<Real> frozen;
  DvceArray5D<Real> shape;

  // A slab in the periodic controls, a sphere in Schwarzschild coordinates.
  KOKKOS_INLINE_FUNCTION
  Real distance(Real x, Real y, Real z) const {
    return flat ? fabs(x - .5) : sqrt(x * x + y * y + z * z);
  }

  template <class Size>
  KOKKOS_INLINE_FUNCTION Real location(const Size &s, int i, int j, int k, int axis) const {
    return distance(s.x1min + (i + (axis == 1 ? 0. : .5)) * s.dx1,
                    s.x2min + (j + (axis == 2 ? 0. : .5)) * s.dx2,
                    s.x3min + (k + (axis == 3 ? 0. : .5)) * s.dx3);
  }

  // Spatial normals 1..3 occupy slots 0..2. The angular divergence
  // (axis 0) uses an extra slot only when angular fluxes are enabled.
  static constexpr int SpatialSlots = 3;
  static constexpr int AngularAxis = 0;
  KOKKOS_INLINE_FUNCTION
  Real &CachedFlux(int m, int axis, int n, int k, int j, int i) const {
    return frozen(m, axis == AngularAxis ? SpatialSlots : axis - 1, n, k, j, i);
  }

  KOKKOS_INLINE_FUNCTION
  Real Scattering(Real radius) const { return (uniform || radius > .25) ? chi : 0.; }

  KOKKOS_INLINE_FUNCTION
  static bool InAbsorber(Real x, Real y, Real z) {
    return SQR(x - .25) + SQR(y - .5) + SQR(z - .5) < SQR(.15);
  }

  // The predictor and moment response use the same opacity layer.
  KOKKOS_INLINE_FUNCTION
  Real FaceDepth(Real loc, Real width, Real dx1, int axis) const {
    return 20. * width * Scattering(loc - (axis == 1 ? .5 * dx1 : 0.));
  }

  template <class Size>
  KOKKOS_INLINE_FUNCTION void ApplyFace(Real &value, const Size &s, int axis, int stage,
                                        int m, int n, int k, int j, int i, Real loc,
                                        Real speed, Real left, Real right) const {
    if (chi > 0.) {
      const Real width = axis == 1 ? s.dx1 : axis == 2 ? s.dx2 : s.dx3;
      const Real t = FaceDepth(loc, width, s.dx1, axis);
      value = .5 * (speed * (left + right) + fabs(speed) * (left - right) / sqrt(1. + t * t));
    }
    if (radius > 0. && loc < radius) Freeze(value, axis, stage, m, n, k, j, i);
  }

  // The explicit contribution must have weights (delta,1-delta)
  // with delta=1-1/(2g), while the stage accumulator already holds
  // (1-g)*F0. This transformed second-stage face gives that identity.
  // Freeze before restriction so each fine subface has a unique current.
  KOKKOS_INLINE_FUNCTION
  void Freeze(Real &value, int axis, int stage, int m, int n, int k, int j, int i) const {
    Real &cache = CachedFlux(m, axis, n, k, j, i);
    if (refresh) {
      constexpr Real g = 0.29289321881345248;
      cache = stage == 1 ? value : cache + (value - cache) / (2. * g * g);
    }
    value = cache;
  }
};
}  // namespace radiation
#endif
