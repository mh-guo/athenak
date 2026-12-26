// Periodic unit cube for the fixed-medium transport experiment. See LICENSE.
#include <cmath>
#include <iomanip>
#include <fstream>
#include "radiation/fixed_projection.hpp"
#include <iostream>
#include <memory>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "radiation/radiation.hpp"
#include "pgen/pgen.hpp"

namespace {
std::unique_ptr<Kokkos::Timer> clock_run;

// Two independent angular packets meet at t=0.25. The other test is an
// oblique Fourier mode on the equilibrium angular shape.
KOKKOS_INLINE_FUNCTION
Real Packet(Real x, Real y, Real z) {
  return exp(5.*(cos(2.*M_PI*x)+cos(2.*M_PI*y)+cos(2.*M_PI*z)-3.));
}

void Measure(ParameterInput *pin, Mesh *pm) {
  Kokkos::fence();
  double seconds = clock_run->seconds();
  auto *pack = pm->pmb_pack;
  auto *rad = pack->prad;
  auto &b = pm->mb_indcs;
  auto u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rad->i0);
  auto dir = rad->nh_c.h_view;
  auto w = rad->prgeo->solid_angles.h_view;
  int packet = pin->GetInteger("problem","packet");
  double vol = pm->mesh_size.dx1*pm->mesh_size.dx2*pm->mesh_size.dx3;
  std::cout << std::setprecision(17) << "FIXED " << pm->time << " " << pm->ncycle
            << " " << seconds << " " << pack->nmb_thispack << std::endl;
  std::ofstream dump;
  if (rad->fixed_medium && rad->fixed_medium->projection) {
    auto &p = *rad->fixed_medium->projection;
    std::cout << "PROJECTION " << p.peak_defect << " " << p.lowest << std::endl;
    if (pin->GetOrAddBoolean("problem","dump",false)) {
      dump.open("rays.bin",std::ios::binary);
      dump.exceptions(std::ofstream::failbit | std::ofstream::badbit);
    }
  }
  for (int n=0; n<rad->prgeo->nangles; ++n) {
    double sum=0., re=0., im=0., low=1.e99, err=0., peak=0.;
    for (int m=0; m<pack->nmb_thispack; ++m) {
      auto s = pack->pmb->mb_size.h_view(m);
      for (int k=b.ks; k<=b.ke; ++k) {
        Real z = CellCenterX(k-b.ks,b.nx3,s.x3min,s.x3max)-0.5;
        for (int j=b.js; j<=b.je; ++j) {
          Real y = CellCenterX(j-b.js,b.nx2,s.x2min,s.x2max)-0.5;
          for (int i=b.is; i<=b.ie; ++i) {
            Real x = CellCenterX(i-b.is,b.nx1,s.x1min,s.x1max)-0.5;
            double a = -u(m,n,k,j,i);
            if (!std::isfinite(a)) std::exit(EXIT_FAILURE);
            if (dump.is_open()) dump.write(reinterpret_cast<const char *>(&a),sizeof(a));
            low = std::min(low,a);
            peak = std::max(peak,std::abs(a));
            sum += a;
            re += a*cos(2.*M_PI*(x+y+z));
            im -= a*sin(2.*M_PI*(x+y+z));
            if (packet && (packet & (n==0 ? 1 : (n==1 ? 2 : 0)))) {
              Real t = pm->time-0.25;
              err += std::abs(a-Packet(x-t*dir(n,1),y-t*dir(n,2),z-t*dir(n,3)));
            }
          }
        }
      }
    }
    std::cout << "RAY " << n << " " << dir(n,1) << " " << dir(n,2) << " "
              << dir(n,3) << " " << w(n) << " " << sum*vol << " " << re*vol
              << " " << im*vol << " " << low << " " << peak << " " << err*vol << "\n";
  }
}
}  // namespace

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  auto *pack = pmy_mesh_->pmb_pack;
  auto *rad = pack->prad;
  if (!rad || restart || !pmy_mesh_->three_d || !pmy_mesh_->strictly_periodic ||
      pack->phydro || pack->pmhd) {
    std::cerr << "Use a fresh periodic 3D radiation-only problem" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  pgen_final_func = Measure;
  auto &b = pmy_mesh_->mb_indcs;
  auto size = pack->pmb->mb_size.d_view;
  auto dir = rad->nh_c.d_view;
  auto u = rad->i0;
  Real v = rad->fixed_medium ? rad->fixed_medium->velocity : 0.;
  int profile = -1;
  if (rad->fixed_medium && rad->fixed_medium->projection) {
    profile = rad->fixed_medium->projection->profile;
  }
  bool pulse = pin->GetOrAddBoolean("problem","pulse",false);
  int packet = pin->GetOrAddInteger("problem","packet",0);
  Real amp = pin->GetOrAddReal("problem","amplitude",0.1);
  par_for("fixed_initial",DevExeSpace(),0,pack->nmb_thispack-1,0,rad->prgeo->nangles-1,
          b.ks,b.ke,b.js,b.je,b.is,b.ie,
  KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
    Real x = CellCenterX(i-b.is,b.nx1,size(m).x1min,size(m).x1max)-0.5;
    Real y = CellCenterX(j-b.js,b.nx2,size(m).x2min,size(m).x2max)-0.5;
    Real z = CellCenterX(k-b.ks,b.nx3,size(m).x3min,size(m).x3max)-0.5;
    Real dop = (1.-v*dir(n,1))/sqrt(1.-v*v);
    if (profile == 2) {
      Real chi, vel[3];
      radiation::Prescribed(profile,x+.5,y+.5,z+.5,1.,v,chi,vel);
      dop = (1.-vel[0]*dir(n,1)-vel[1]*dir(n,2))/sqrt(1.-vel[0]*vel[0]-vel[1]*vel[1]);
    }
    if (pulse) {
      u(m,n,k,j,i) = x >= -.25 && x < 0. ? -1. : 0.;
    } else if (packet) {
      bool active = (packet & (n==0 ? 1 : (n==1 ? 2 : 0))) != 0;
      u(m,n,k,j,i) = active ? -Packet(x+.25*dir(n,1),y+.25*dir(n,2),z+.25*dir(n,3)) : 0.;
    } else {
      u(m,n,k,j,i) = -(1.+amp*cos(2.*M_PI*(x+y+z)))/(dop*dop*dop*dop);
    }
  });
  Kokkos::fence();
  clock_run = std::make_unique<Kokkos::Timer>();
}
