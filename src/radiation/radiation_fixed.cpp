// AthenaK fixed-medium grey transport experiment. See LICENSE for terms.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "radiation/radiation.hpp"
#include "reconstruct/plm.hpp"
#include "fixed_projection.hpp"

namespace radiation {
namespace {
void RejectFixed(const char *reason) {
  std::cerr << "Invalid fixed_transport configuration: " << reason << std::endl;
  std::exit(EXIT_FAILURE);
}

// Reconstruct both sides of one face. Stored intensities in flat space are -I.
KOKKOS_INLINE_FUNCTION
Real SplitFace(Real a, Real b, Real c, Real d, Real left, Real mu,
               Real centered, bool plm) {
  Real l = b, r = c, unused;
  if (plm) {
    PLM(a,b,c,l,unused);
    PLM(b,c,d,unused,r);
  }
  Real f = left*l + (mu-left)*r;
  // Optional smooth-wave control. Keep PLM for drift and numerical diffusion.
  if (centered != 0.) {
    f += centered*((7.*(b+c)-(a+d))/12. - 0.5*(l+r));
  }
  return f;
}

// The experiment uses a single periodic block so that every angular and
// moment stencil, including internal iterations, has identical face ownership.
KOKKOS_INLINE_FUNCTION
int Neighbor(int q, int axis, int sign, int n) {
  int stride = axis == 0 ? 1 : (axis == 1 ? n : n*n);
  int r = (q/stride)%n + sign;
  return q + stride*(sign + (r < 0 ? n : (r >= n ? -n : 0)));
}

KOKKOS_INLINE_FUNCTION
Real Derivative(const DvceArray2D<Real> &x, int row, int q, int a, int n) {
  return (8.*(x(row,Neighbor(q,a,1,n))-x(row,Neighbor(q,a,-1,n))) -
          x(row,Neighbor(q,a,2,n))+x(row,Neighbor(q,a,-2,n)))/12.;
}

void ConfigureProjection(Radiation &rad, Mesh *pm, ParameterInput *pin, bool center4) {
  auto &b = pm->mb_indcs;
  auto &size = pm->mesh_size;
  int n = b.nx1, cells = n*n*n, nr = rad.prgeo->nangles;
  if (pm->pmb_pack->nmb_thispack != 1 || n != b.nx2 || n != b.nx3 || n < 5 ||
      size.x1min != 0. || size.x2min != 0. || size.x3min != 0. ||
      size.x1max != 1. || size.x2max != 1. || size.x3max != 1. || !center4) {
    RejectFixed("projection requires one periodic unit cube and fixed_center4");
  }
  rad.fixed_medium->projection = std::make_unique<FixedProjection>();
  auto &p = *rad.fixed_medium->projection;
  int profile = p.profile = pin->GetInteger("radiation","fixed_profile");
  p.iterations = pin->GetOrAddInteger("radiation","fixed_holo",0);
  p.bound = pin->GetOrAddBoolean("radiation","fixed_bound",false);
  p.audit = pin->GetOrAddBoolean("radiation","fixed_audit",true);
  p.shift_speed = pin->GetOrAddReal("radiation","fixed_shift",0.);
  Real opacity = rad.fixed_medium->sigma, speed = rad.fixed_medium->velocity;
  if (profile < 0 || profile > 2 || !(opacity > 0.) || fabs(speed) > .1 ||
      p.iterations < 0 || (!rad.fixed_medium->sdirk && p.iterations) ||
      !std::isfinite(p.shift_speed) || p.shift_speed < 0. ||
      (p.bound && speed != 0.) || pin->GetOrAddInteger("problem","packet",0)) {
    RejectFixed("invalid profile, speed, angular packet, projection or static bound");
  }
  p.minimum_sigma = profile == 2 ? opacity*.5 :
                    (profile == 1 ? std::min(opacity,Real(.1)) : opacity);
  Kokkos::realloc(p.sigma,cells);
  Kokkos::realloc(p.dop,nr,cells);
  Kokkos::realloc(p.face,6,nr,cells);
  Kokkos::realloc(p.flux,3,nr,cells);
  Kokkos::realloc(p.increment,nr,cells);
  Kokkos::realloc(p.moments,4,cells);
  Kokkos::realloc(p.correction,4,cells);
  if (p.audit) {
    Kokkos::realloc(p.defect,nr,cells);
    Kokkos::realloc(p.peak,2*cells);
  }
  auto sigma = p.sigma;
  auto dop = p.dop;
  auto face = p.face;
  auto dir = rad.nh_c.d_view;
  par_for("profile_coefficients",DevExeSpace(),0,nr-1,0,cells-1,
  KOKKOS_LAMBDA(int r, int q) {
    Real x = (q%n+.5)/n, y = ((q/n)%n+.5)/n, z = (q/(n*n)+.5)/n;
    Real chi, v[3];
    Prescribed(profile,x,y,z,opacity,speed,chi,v);
    if (r == 0) sigma(q) = chi;
    dop(r,q) = (1.-dir(r,1)*v[0]-dir(r,2)*v[1])/sqrt(1.-v[0]*v[0]-v[1]*v[1]);
    for (int a=0; a<3; ++a) {
      int j = Neighbor(q,a,1,n);
      Real other, u[3];
      Prescribed(profile,(j%n+.5)/n,((j/n)%n+.5)/n,(j/(n*n)+.5)/n,opacity,speed,other,u);
      Real vx = .5*(u[0]+v[0]), vy = .5*(u[1]+v[1]);
      Real df = (1.-dir(r,1)*vx-dir(r,2)*vy)/sqrt(1.-vx*vx-vy*vy);
      Real t = 10.*(chi+other)*df/n, mu = dir(r,a+1);
      Real wt = -expm1(-t*t), adv = .5*(u[a]+v[a])*wt;
      Real slow = fabs(mu)*sqrt(wt)/t, fast = fabs(mu)*sqrt(-expm1(-t*t*t*t))/t;
      Real plus = mu > 0. ? slow : fast, minus = mu > 0. ? -fast : -slow;
      face(a,r,q) = fabs(mu) > 1.e-30 && t > 1.e-8 ?
          plus*(mu-adv-minus)/(plus-minus)+fmax(adv,0.) : fmax(mu,0.);
      face(a+3,r,q) = fabs(mu) > 1.e-30 && t > 1.e-8 ? wt*(mu-adv) : 0.;
    }
  });
}

// Solve e + h div f = J, f + k grad e = H. J,H are angular moments
// of the local inverse applied to the current full residual. Always use
// a common relaxation to preserve the periodic static energy integral.
void MomentCorrection(FixedProjection &p, int n, Real d, Real shift) {
  auto m = p.moments, x = p.correction;
  auto sigma = p.sigma;
  Real h = d*n/(1.+shift);
  Real max_k = d*n/(3.*(1.+shift+d*p.minimum_sigma));
  Real omega = 1./(1.+3.*h*max_k);  // bound |D4|^2 < 2 per dimension
  for (int it=0; it<=p.iterations; ++it) {
    par_for("moment_gradient",DevExeSpace(),0,n*n*n-1,KOKKOS_LAMBDA(int q) {
      Real k = d*n/(3.*(1.+shift+d*sigma(q)));
      for (int a=0; a<3; ++a) x(a+1,q) = m(a+1,q)-k*Derivative(x,0,q,a,n);
    });
    if (it == p.iterations) break;
    par_for("moment_divergence",DevExeSpace(),0,n*n*n-1,KOKKOS_LAMBDA(int q) {
      Real div = 0.;
      for (int a=0; a<3; ++a) div += Derivative(x,a+1,q,a,n);
      x(0,q) += omega*(m(0,q)-h*div-x(0,q));
    });
  }
}

void ProjectedStep(Radiation &rad, Mesh *pm, int stage) {
  auto &p = *rad.fixed_medium->projection;
  int n = pm->mb_indcs.nx1, ng = pm->mb_indcs.ng, cells = n*n*n;
  int nr = rad.prgeo->nangles;
  auto u = rad.i0, base = rad.i1;
  auto dir = rad.nh_c.d_view;
  auto weights = rad.prgeo->solid_angles.d_view;
  auto sigma = p.sigma, peak = p.peak;
  auto face = p.face, flux = p.flux;
  auto dop = p.dop, z = p.increment, moment = p.moments, corr = p.correction;
  auto prior = p.defect;
  bool bound = p.bound, implicit = rad.fixed_medium->sdirk, holo = p.iterations > 0;
  Real g = 1.-1./sqrt(2.), ratio = (1.-g)/g;
  Real d = pm->dt*(implicit ? g : 1.), shift = d*n*p.shift_speed;
  int passes = implicit ? rad.fixed_medium->passes : 1;
  for (int pass=0; pass<passes+static_cast<int>(p.audit && implicit); ++pass) {
    bool audit = pass == passes, second = stage == 2 && pass == 0;
    par_for("project_faces",DevExeSpace(),0,nr-1,0,cells-1,
    KOKKOS_LAMBDA(int r, int q) {
      int i = q%n+ng, j = q/n%n+ng, k = q/(n*n)+ng;
      for (int a=0; a<3; ++a) {
        Real mu = dir(r,a+1);
        int di = a == 0, dj = a == 1, dk = a == 2;
        Real l = u(0,r,k,j,i), h = u(0,r,k+dk,j+dj,i+di);
        Real f = SplitFace(u(0,r,k-dk,j-dj,i-di),l,h,u(0,r,k+2*dk,j+2*dj,i+2*di),
                           face(a,r,q),mu,face(3+a,r,q),true);
        // AthenaK stores -I. An empty upwind cell cannot emit a ray.
        if (bound) {
          Real cap = 2.*fabs(mu)*fmax(mu >= 0. ? -l : -h,0.);
          f = mu >= 0. ? fmax(-cap,fmin(0.,f)) : fmin(cap,fmax(0.,f));
        }
        flux(a,r,q) = f;
      }
    });
    par_for("project_local",DevExeSpace(),0,cells-1,KOKKOS_LAMBDA(int q) {
      int i = q%n+ng, j = q/n%n+ng, k = q/(n*n)+ng;
      Real ds = d*sigma(q), total = 0., norm = 0.;
      for (int r=0; r<nr; ++r) {
        Real D = dop(r,q);
        norm += weights(r)/(D*D);
        total += weights(r)*D*D*u(0,r,k,j,i);
      }
      Real rhs = 0., den = 0., err = 0., s = 1.+shift;
      for (int r=0; r<nr; ++r) {
        Real D = dop(r,q), val = u(0,r,k,j,i);
        Real div = 0.;
        for (int a=0; a<3; ++a) div += flux(a,r,q)-flux(a,r,Neighbor(q,a,-1,n));
        Real diff = ds*(total/(norm*D*D*D)-D*val)-d*n*div;
        if (implicit) {
          Real &b = base(0,r,k,j,i);
          if (second) b += ratio*(val-b);
          diff += b-val;
        }
        if (audit) {
          if (stage == 1) prior(r,q) = diff;
          if (stage == 2) diff += ratio*prior(r,q);
          err = fmax(err,fabs(diff));
        } else if (implicit) {
          Real inv = 1./(s+ds*D);
          z(r,q) = diff*inv;
          rhs += weights(r)*D*D*z(r,q);
          den += weights(r)*s*inv/(D*D);
        } else {
          u(0,r,k,j,i) = stage == 1 ? val+diff : .5*(base(0,r,k,j,i)+val+diff);
        }
      }
      if (audit) peak(q) = err;
      if (audit || !implicit) return;
      Real gain = ds*rhs/den, e = 0., f[3] = {};
      for (int r=0; r<nr; ++r) {
        Real D = dop(r,q);
        Real dz = z(r,q)+gain/((s+ds*D)*D*D*D);
        if (!holo) {
          u(0,r,k,j,i) += dz;
        } else {
          z(r,q) = dz;
          Real wt = weights(r)*dz/(4.*M_PI);
          e += wt;
          for (int a=0; a<3; ++a) f[a] += wt*dir(r,a+1);
        }
      }
      if (holo) {
        corr(0,q) = moment(0,q) = e;
        for (int a=0; a<3; ++a) moment(a+1,q) = f[a];
      }
    });
    if (audit) {
      // Read the residual after the last pass together with the minima below.
      break;
    }
    if (holo) {
      MomentCorrection(p,n,d,shift);
      par_for("moment_lift",DevExeSpace(),0,nr-1,0,cells-1,
      KOKKOS_LAMBDA(int r, int q) {
        Real delta = z(r,q)+corr(0,q)-moment(0,q);
        for (int a=0; a<3; ++a) delta += 3.*dir(r,a+1)*(corr(a+1,q)-moment(a+1,q));
        u(0,r,q/(n*n)+ng,q/n%n+ng,q%n+ng) += delta;
      });
    }
    // Periodic faces on this one-block mesh. The task graph exchanges
    // ghosts after each stage. Only interior passes need these face copies.
    if (pass+1 < passes || (p.audit && implicit)) {
      par_for("project_wrap",DevExeSpace(),0,nr-1,0,n*n-1,KOKKOS_LAMBDA(int r, int q) {
        int i = q%n+ng, j = q/n+ng;
        for (int l=0; l<2; ++l) {
          for (int side=0; side<2; ++side) {
            int to = side ? ng+n+l : ng-1-l, from = side ? ng+l : ng+n-1-l;
            u(0,r,j,i,to) = u(0,r,j,i,from);
            u(0,r,j,to,i) = u(0,r,j,from,i);
            u(0,r,to,j,i) = u(0,r,from,j,i);
          }
        }
      });
    }
  }
  if (p.audit) {
    // Deterministic audit only. Keep one extrema pair per cell and scan
    // the small host mirror. Timed runs omit the audit and all copies.
    par_for("stage_minimum",DevExeSpace(),0,cells-1,KOKKOS_LAMBDA(int q) {
      Real low = 1.e99;
      for (int r=0; r<nr; ++r) {
        Real val = -u(0,r,q/(n*n)+ng,q/n%n+ng,q%n+ng);
        low = fmin(low,val);
      }
      peak(cells+q) = low;
      if (!implicit) peak(q) = 0.;
    });
    auto report = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),peak);
    for (int q=0; q<cells; ++q) {
      p.lowest = std::min(p.lowest,report(cells+q));
      p.peak_defect = std::max(p.peak_defect,report(q));
    }
  }
}
}  // namespace

void Radiation::ConfigureFixedTransport(ParameterInput *pin) {
  auto *pm = pmy_pack->pmesh;
  auto &coord = pmy_pack->pcoord->coord_data;
  auto method = pin->GetString("radiation","fixed_transport");
  if (method != "sdirk2" && method != "rk2") RejectFixed("choose rk2 or sdirk2");
  if (global_variable::nranks != 1 || !pm->three_d || pm->multilevel ||
      !pm->strictly_periodic || pm->mb_indcs.ng < 2 || !coord.is_minkowski ||
      coord.bh_excise || angular_fluxes || is_hydro_enabled || is_mhd_enabled ||
      are_units_enabled || psrc != nullptr || !fixed_fluid ||
      pin->GetString("time","evolution") != "dynamic" ||
      pin->GetOrAddString("time","integrator","rk2") != "rk2") {
    RejectFixed("requires one rank, periodic uniform 3D Minkowski space, two ghosts, "
                "dynamic rk2 driver, fixed_fluid, no gas, units, angular fluxes or sources");
  }
  auto recon = pin->GetOrAddString("radiation","reconstruct","plm");
  if (recon != "plm" && recon != "dc") RejectFixed("requires plm or dc");
  bool center4 = pin->GetOrAddBoolean("radiation","fixed_center4",false);
  if (center4 && recon != "plm") RejectFixed("fixed_center4 requires plm");
  fixed_medium = std::make_unique<FixedMedium>();
  auto &medium = *fixed_medium;
  medium.sdirk = method == "sdirk2";
  medium.passes = pin->GetOrAddInteger("radiation","fixed_passes",4);
  medium.sigma = pin->GetReal("radiation","fixed_sigma");
  medium.velocity = pin->GetOrAddReal("radiation","fixed_v",0.);
  if (medium.passes < 1 || medium.sigma < 0. || !std::isfinite(medium.sigma) ||
      !(std::abs(medium.velocity) < 1.)) RejectFixed("invalid passes, scattering rate or speed");
  if (pin->DoesParameterExist("radiation","fixed_profile")) {
    ConfigureProjection(*this,pm,pin,center4);
    return;
  }
  // Precompute the constant-medium split and Lorentz factors once.
  auto &s = pm->mesh_size;
  Real dx[3] = {s.dx1,s.dx2,s.dx3};
  Kokkos::realloc(medium.coeff,prgeo->nangles,9);
  auto c = medium.coeff.h_view;
  for (int n=0; n<prgeo->nangles; ++n) {
    Real dop = (1.-medium.velocity*nh_c.h_view(n,1))/std::sqrt(1.-medium.velocity*medium.velocity);
    c(n,0) = dop;
    c(n,1) = prgeo->solid_angles.h_view(n)*dop*dop;
    c(n,2) = 1./(dop*dop*dop);
    Real rate = 0.;
    for (int a=0; a<3; ++a) {
      Real mu = nh_c.h_view(n,a+1);
      Real tau = 20.*dx[a]*medium.sigma*dop;
      Real l = std::max(mu,Real(0));
      c(n,6+a) = 0.;
      if (tau > 1.e-8 && std::abs(mu) > 1.e-30) {
        Real wt = -std::expm1(-tau*tau);
        Real u = std::abs(mu)*std::sqrt(wt)/tau;
        Real v = std::abs(mu)*std::sqrt(-std::expm1(-tau*tau*tau*tau))/tau;
        Real plus = mu > 0. ? u : v;
        Real minus = mu > 0. ? -v : -u;
        Real adv = a == 0 ? medium.velocity*wt : 0.;
        if (center4) c(n,6+a) = wt*(mu-adv);
        l = plus*(mu-adv-minus)/(plus-minus)+std::max(adv,Real(0));
      }
      c(n,3+a) = l;
      rate += (2.*l-mu)/dx[a];
    }
    medium.rate = std::max(medium.rate,rate);
  }
  medium.coeff.modify<HostMemSpace>();
  medium.coeff.sync<DevExeSpace>();
}

TaskStatus Radiation::FixedTransport(Driver *driver, int stage) {
  auto *pm = pmy_pack->pmesh;
  const auto &medium = *fixed_medium;
  if (medium.projection) {
    ProjectedStep(*this,pm,stage);
    return TaskStatus::complete;
  }
  auto &b = pm->mb_indcs;
  int nm = pmy_pack->nmb_thispack, na = prgeo->nangles;
  auto u = i0, base = i1;
  auto fx = iflx.x1f, fy = iflx.x2f, fz = iflx.x3f;
  auto c = medium.coeff.d_view;
  auto dir = nh_c.d_view;
  auto w = prgeo->solid_angles.d_view;
  Real dx = pm->mesh_size.dx1, dy = pm->mesh_size.dx2, dz = pm->mesh_size.dx3;
  bool plm = recon_method == ReconstructionMethod::plm;
  bool implicit = medium.sdirk;
  Real g = 1.-1./std::sqrt(2.);
  Real d = pm->dt*(implicit ? g : 1.);
  Real ds = d*medium.sigma;
  // A common diagonal shift preserves the collision invariant at finite pass count.
  Real shift = implicit ? d*medium.rate : 0.;
  int count = implicit ? medium.passes : 1;
  for (int pass=0; pass<count; ++pass) {
    if (medium.sigma == 0.) {
      CalculateFluxes(driver,stage);
    } else {
      par_for("fixed_faces",DevExeSpace(),0,nm-1,0,na-1,b.ks,b.ke+1,b.js,b.je+1,b.is,b.ie+1,
      KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
        fx(m,n,k,j,i) = SplitFace(u(m,n,k,j,i-2),u(m,n,k,j,i-1),u(m,n,k,j,i),
                                  u(m,n,k,j,i+1),c(n,3),dir(n,1),c(n,6),plm);
        fy(m,n,k,j,i) = SplitFace(u(m,n,k,j-2,i),u(m,n,k,j-1,i),u(m,n,k,j,i),
                                  u(m,n,k,j+1,i),c(n,4),dir(n,2),c(n,7),plm);
        fz(m,n,k,j,i) = SplitFace(u(m,n,k-2,j,i),u(m,n,k-1,j,i),u(m,n,k,j,i),
                                  u(m,n,k+1,j,i),c(n,5),dir(n,3),c(n,8),plm);
      });
    }
    bool second = implicit && stage == 2 && pass == 0;
    par_for("fixed_exchange",DevExeSpace(),0,nm-1,b.ks,b.ke,b.js,b.je,b.is,b.ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real num = 0., den = 0.;
      for (int n=0; n<na; ++n) {
        Real x = u(m,n,k,j,i);
        Real div = (fx(m,n,k,j,i+1)-fx(m,n,k,j,i))/dx +
                   (fy(m,n,k,j+1,i)-fy(m,n,k,j,i))/dy +
                   (fz(m,n,k+1,j,i)-fz(m,n,k,j,i))/dz;
        Real &rhs = base(m,n,k,j,i);
        if (second) rhs += ((1.-g)/g)*(x-rhs);
        Real a = 1.+shift;
        Real inv = implicit ? 1./(a+ds*c(n,0)) : 1.;
        Real z = implicit ? (rhs+shift*x-d*div)*inv : x;
        num += c(n,1)*z;
        den += w(n)*a*inv/(c(n,0)*c(n,0));
        u(m,n,k,j,i) = implicit ? z : x-d*div-ds*c(n,0)*x;
      }
      // Rank-one inverse for isotropic comoving scattering.
      Real gain = ds*num/den;
      for (int n=0; n<na; ++n) {
        Real &x = u(m,n,k,j,i);
        x += gain*c(n,2)/(implicit ? 1.+shift+ds*c(n,0) : 1.);
        if (!implicit && stage == 2) x = 0.5*(base(m,n,k,j,i)+x);
      }
    });
    // The driver's outer exchange covers the last pass. All neighbors are local.
    if (pass+1 < count) {
      if (SendI(driver,stage) != TaskStatus::complete ||
          RecvI(driver,stage) != TaskStatus::complete) RejectFixed("nonlocal ghost exchange");
    }
  }
  return TaskStatus::complete;
}
}  // namespace radiation
