#ifndef PGEN_TESTS_MICHEL_STATE_HPP_
#define PGEN_TESTS_MICHEL_STATE_HPP_
// See LICENSE for terms.
// Fixed Schwarzschild, gamma=4/3, unit critical density. The temperature
// variable y=T/Tc removes the radius dependence of the sonic normalization.
KOKKOS_INLINE_FUNCTION
static MHDPrim1D MichelState(Real x, Real y, Real z, Real rc, Real dx, Real px) {
  MHDPrim1D w{};
  const Real r = sqrt(x*x+y*y+z*z);
  if (r <= 1.) {
    w.d = dx;
    w.e = 3.*px;
    return w;
  }
  const Real f = 2./r, hc = 1.5/(rc-3.);
  const Real a = SQR(SQR(rc/r))/(2.*rc);
  // The stationary point brackets the two roots outside the horizon.
  // For r <= 2 the residual decreases monotonically.
  Real lo = 0., hi = 16.*sqrt(rc/r)+4.;
  if (r > 2.) {
    Real l = lo, h = hi;
    for (int it=0; it<60; ++it) {
      Real t = .5*(l+h);
      if (hc*(1.-f)*SQR(t*t*t)*t > a*(3.+2.*hc*t)) h = t;
      else l = t;
    }
    if (r > rc) lo = h;
    else hi = h;
  }
  for (int it=0; it<64; ++it) {
    Real t = .5*(lo+hi);
    Real h = hc*t;
    Real eq = (h-hc)*(2.+h+hc)+SQR(1.+h)*(a/SQR(t*t*t)-f)
              + 1.5/rc*SQR(1.+hc);
    if ((eq > 0.) == (r > rc)) hi = t;
    else lo = t;
  }
  const Real t = (r == rc) ? 1. : .5*(lo+hi);
  w.d = t*t*t;
  w.e = .75*hc*t*w.d;
  const Real ur = -sqrt(a)/w.d;
  // Rationalized ingoing root stays finite at r=2.
  const Real ut = (1.+(1.+f)*ur*ur)/(sqrt(1.-f+ur*ur)-f*ur);
  const Real v = (ur+f*ut/(1.+f))/r;
  w.vx = v*x;
  w.vy = v*y;
  w.vz = v*z;
  return w;
}

#endif
