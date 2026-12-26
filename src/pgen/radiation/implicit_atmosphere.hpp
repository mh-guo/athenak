// Static Schwarzschild atmosphere in grey thermal equilibrium.
#include "coordinates/cartesian_ks.hpp"
#include "eos/ideal_c2p_hyd.hpp"

namespace {
KOKKOS_INLINE_FUNCTION
HydPrim1D Atmosphere(Real x, Real y, Real z) {
  Real r=sqrt(x*x+y*y+z*z), f=2./r, red=sqrt(1.-f);
  Real T=.1/red, T0=.1/sqrt(2./3.);
  Real rho=pow(T/T0,1.5)*exp(1./T0-1./T);
  Real shift=f/(r*(1.+f)*red);
  return {rho,x*shift,y*shift,z*shift,1.5*rho*T};
}

void FillAtmosphere(Mesh *pm, bool initial) {
  auto *pack=pm->pmb_pack;
  auto b=pm->mb_indcs;
  auto s=pm->mesh_size;
  auto u=pack->phydro->u0, q=pack->prad->i0;
  auto nh=pack->prad->nh_c.d_view;
  auto cov=pack->prad->tetcov_c, tet=pack->prad->tet_c;
  int nr=pack->prad->prgeo->nangles;
  par_for("static_bath",DevExeSpace(),0,b.ke+b.ng,0,b.je+b.ng,0,b.ie+b.ng,
  KOKKOS_LAMBDA(int k,int j,int i) {
    if (!initial && i>=b.is && i<=b.ie && j>=b.js && j<=b.je && k>=b.ks && k<=b.ke) return;
    Real x=CellCenterX(i-b.is,b.nx1,s.x1min,s.x1max);
    Real y=CellCenterX(j-b.js,b.nx2,s.x2min,s.x2max);
    Real z=CellCenterX(k-b.ks,b.nx3,s.x3min,s.x3max);
    auto w=Atmosphere(x,y,z);
    Real gl[4][4],gu[4][4];
    Real factor=ComputeMetricAndKSFactor(x,y,z,false,0.,gl,gu);
    HydCons1D cons;
    SingleP2C_IdealGRHyd(gl,gu,w,5./3.,cons,factor);
    u(0,IDN,k,j,i)=cons.d;
    u(0,IEN,k,j,i)=cons.e;
    u(0,IM1,k,j,i)=cons.mx;
    u(0,IM2,k,j,i)=cons.my;
    u(0,IM3,k,j,i)=cons.mz;
    for (int n=0;n<nr;++n) {
      Real t=0.;
      for (int a=0;a<4;++a) t+=nh(n,a)*cov(0,a,0,k,j,i);
      q(0,n,k,j,i)=.01*tet(0,0,0,k,j,i)/(4.*M_PI*t*t*t);
    }
  });
}

void BathBoundary(Mesh *pm) { FillAtmosphere(pm,false); }

void BathFinish(ParameterInput *,Mesh *pm) {
  auto *pack=pm->pmb_pack;
  auto b=pm->mb_indcs;
  auto s=pm->mesh_size;
  auto w=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pack->phydro->w0);
  auto q=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pack->prad->i0);
  auto dir=pack->prad->nh_c.h_view;
  auto wt=pack->prad->prgeo->solid_angles.h_view;
  auto cov=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pack->prad->tetcov_c);
  auto tet=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pack->prad->tet_c);
  double dn=0.,temp=0.,velocity=0.,intensity=0.,norm=0.,peak=0.;
  for (int k=b.ks;k<=b.ke;++k) for (int j=b.js;j<=b.je;++j)
    for (int i=b.is;i<=b.ie;++i) {
      Real x=CellCenterX(i-b.is,b.nx1,s.x1min,s.x1max);
      Real y=CellCenterX(j-b.js,b.nx2,s.x2min,s.x2max);
      Real z=CellCenterX(k-b.ks,b.nx3,s.x3min,s.x3max);
      auto ref=Atmosphere(x,y,z);
      Real rho=w(0,IDN,k,j,i);
      dn+=fabs(rho/ref.d-1.);
      temp+=fabs(w(0,IEN,k,j,i)/rho*ref.d/ref.e-1.);
      double err=sqrt(SQR(w(0,IVX,k,j,i)-ref.vx)+SQR(w(0,IVY,k,j,i)-ref.vy)
                      +SQR(w(0,IVZ,k,j,i)-ref.vz));
      velocity+=err;
      peak=std::max(err,peak);
      for (int n=0;n<pack->prad->prgeo->nangles;++n) {
        Real t=0.;
        for (int a=0;a<4;++a) t+=dir(n,a)*cov(0,a,0,k,j,i);
        Real val=.01*tet(0,0,0,k,j,i)/(4.*M_PI*t*t*t);
        intensity+=wt(n)*fabs(val-q(0,n,k,j,i));
        norm+=wt(n)*fabs(val);
      }
    }
  double num=b.nx1*b.nx2*b.nx3;
  std::cout << std::setprecision(17) << "BATH " << pm->time << " " << pm->ncycle
            << " " << dn/num << " " << temp/num << " " << velocity/num << " "
            << peak << " " << intensity/norm << " " << StageStats(pack->prad).peak_change << std::endl;
}
}  // namespace
