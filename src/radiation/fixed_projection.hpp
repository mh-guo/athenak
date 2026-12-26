#ifndef RADIATION_FIXED_PROJECTION_HPP_
#define RADIATION_FIXED_PROJECTION_HPP_
// Single-block periodic experiment. See LICENSE for terms.
#include <memory>

#include "athena.hpp"

namespace radiation {
struct FixedProjection {
  int profile, iterations;
  bool bound, audit;
  Real shift_speed, minimum_sigma, peak_defect = 0., lowest = 1.e99;
  DvceArray1D<Real> sigma, peak;
  DvceArray2D<Real> dop, increment, defect, moments, correction;
  DvceArray3D<Real> face, flux;
};

// Owned only by the prescribed periodic transport experiment.
struct FixedMedium {
  bool sdirk = false;
  int passes = 0;
  Real sigma = 0., velocity = 0., rate = 0.;
  DualArray2D<Real> coeff;
  std::unique_ptr<FixedProjection> projection;
};

// All coordinates run from zero to one. The tapered rotating layer has
// periodic velocities and a denser midplane. The profile is prescribed.
KOKKOS_INLINE_FUNCTION
void Prescribed(int profile, Real x, Real y, Real z, Real opacity, Real speed,
                Real &sigma, Real *v) {
  sigma = opacity;
  v[0] = speed;
  v[1] = v[2] = 0.;
  if (profile == 1 && x >= .5) sigma = .1;
  if (profile == 2) {
    Real a = 2.*M_PI*(x-.5), b = 2.*M_PI*(y-.5), c = 2.*M_PI*(z-.5);
    Real taper = exp(.6*(cos(a)+cos(b)-2.));
    sigma *= .5+.5*taper*exp(3.*(cos(c)-1.));
    v[0] = -speed*taper*sin(b);
    v[1] =  speed*taper*sin(a);
  }
}
}  // namespace radiation
#endif
