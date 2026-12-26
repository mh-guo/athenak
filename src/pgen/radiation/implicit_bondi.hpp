// Short, coupled Schwarzschild accretion test. The initial gas is the
// Michel profile with optional rotation at fixed radial mass flux.
// Radiation starts in comoving LTE. The flow need not be stationary.
#include "pgen/tests/michel_state.hpp"
namespace {
Real sonic_radius=6., equatorial_uphi=0.;

void FillAccretion(Mesh *pm,bool initial) {
  const Real rc=sonic_radius, ell=equatorial_uphi;
  auto pack=pm->pmb_pack;
  auto b=pm->mb_indcs;
  auto size=pack->pmb->mb_size.d_view;
  auto bc=pack->pmb->mb_bcs.d_view;
  auto geom=pack->pcoord->coord_data;
  auto exc=pack->pcoord->excision_floor;
  auto gas=pack->phydro->u0;
  auto w=pack->phydro->w0;
  auto *rad=pack->prad;
  auto q=rad->i0;
  auto nh=rad->nh_c.d_view;
  auto cov=rad->tetcov_c, tet=rad->tet_c, trans=rad->norm_to_tet;
  int nr=rad->prgeo->nangles;
  Real ar=rad->arad,floor=rad->n_0_floor;
  par_for("radiative_michel",DevExeSpace(),0,pack->nmb_thispack-1,0,b.ke+b.ng,
          0,b.je+b.ng,0,b.ie+b.ng,KOKKOS_LAMBDA(int m,int k,int j,int i) {
    if (!initial && !(
        (i<b.is && bc(m,BoundaryFace::inner_x1)==BoundaryFlag::user) ||
        (i>b.ie && bc(m,BoundaryFace::outer_x1)==BoundaryFlag::user) ||
        (j<b.js && bc(m,BoundaryFace::inner_x2)==BoundaryFlag::user) ||
        (j>b.je && bc(m,BoundaryFace::outer_x2)==BoundaryFlag::user) ||
        (k<b.ks && bc(m,BoundaryFace::inner_x3)==BoundaryFlag::user) ||
        (k>b.ke && bc(m,BoundaryFace::outer_x3)==BoundaryFlag::user))) return;
    auto s=size(m);
    Real x=CellCenterX(i-b.is,b.nx1,s.x1min,s.x1max);
    Real y=CellCenterX(j-b.js,b.nx2,s.x2min,s.x2max);
    Real z=CellCenterX(k-b.ks,b.nx3,s.x3min,s.x3max);
    auto v=MichelState(x,y,z,rc,geom.dexcise,geom.pexcise);
    if (exc(m,k,j,i)) {
      v.d=geom.dexcise; v.e=3.*geom.pexcise;
      v.vx=v.vy=v.vz=0.;
    } else if (ell!=0.) {
      // Prescribe covariant u_phi = ell sin^2(theta), keeping Michel u^r.
      // Ingoing Kerr-Schild normalization, rationalized at the horizon.
      const Real r2=x*x+y*y+z*z, r=sqrt(r2), f=2./r;
      const Real ur=-SQR(rc/r)/(sqrt(2.*rc)*v.d);
      const Real omega=ell/r2;  // u^phi, not dphi/dt
      const Real bperp=1.+SQR(omega)*(x*x+y*y);
      const Real ut=(bperp+(1.+f)*SQR(ur))/(sqrt(SQR(ur)+(1.-f)*bperp)-f*ur);
      const Real vr=(ur+f*ut/(1.+f))/r;
      v.vx=vr*x-omega*y;
      v.vy=vr*y+omega*x;
      v.vz=vr*z;
    }
    Real gl[4][4],gu[4][4];
    Real ks=ComputeMetricAndKSFactor(x,y,z,false,0.,gl,gu);
    HydCons1D cons;
    SingleP2C_IdealGRHyd(gl,gu,{v.d,v.vx,v.vy,v.vz,v.e},4./3.,cons,ks);
    gas(m,IDN,k,j,i)=cons.d; gas(m,IEN,k,j,i)=cons.e;
    gas(m,IM1,k,j,i)=cons.mx; gas(m,IM2,k,j,i)=cons.my; gas(m,IM3,k,j,i)=cons.mz;
    if (initial) {
      w(m,IDN,k,j,i)=v.d; w(m,IEN,k,j,i)=v.e;
      w(m,IVX,k,j,i)=v.vx; w(m,IVY,k,j,i)=v.vy; w(m,IVZ,k,j,i)=v.vz;
    }
    Real u[4]={1.,v.vx,v.vy,v.vz}, vt[4]={};
    for (int a=1;a<4;++a) for (int l=1;l<4;++l) u[0]+=gl[a][l]*u[a]*u[l];
    u[0]=sqrt(u[0]);
    for (int a=0;a<4;++a) for (int l=0;l<4;++l) vt[a]+=trans(m,a,l,k,j,i)*u[l];
    Real bb=ar*SQR(SQR(v.e/(3.*v.d)))/(4.*M_PI);
    for (int n=0;n<nr;++n) {
      Real t=0.;
      for (int a=0;a<4;++a) t+=nh(n,a)*cov(m,a,0,k,j,i);
      Real d=vt[0]-vt[1]*nh(n,1)-vt[2]*nh(n,2)-vt[3]*nh(n,3);
      q(m,n,k,j,i)=exc(m,k,j,i) || fabs(t)<floor ? 0. :
          tet(m,0,0,k,j,i)*t*bb/SQR(SQR(d));
    }
  });
}

void AccretionBoundary(Mesh *pm) { FillAccretion(pm,false); }

void AccretionFinish(ParameterInput *,Mesh *pm) {
  Kokkos::fence();
  auto *rad=pm->pmb_pack->prad;
  const auto stats = StageStats(rad);
  double v[3]={timer->seconds(),stats.peak_change,-stats.minimum_ray};
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE,v,3,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank==0)
    std::cout << std::setprecision(17) << "ACCRETION " << pm->time << " " << pm->ncycle
      << " " << pm->nmb_total << " " << v[0] << " " << v[1] << " " << -v[2] << std::endl;
  if (rad->implicit) rad->implicit->ReportVet();
  WriteHybrid(pm,true);
}

void StartAccretion(Mesh *pm,bool restart) {
  auto *p=pm->pmb_pack;
  auto geom=p->pcoord->coord_data;
  if (restart || !pm->three_d || !p->phydro || !p->prad || !p->prad->rad_source ||
      geom.is_minkowski || !geom.bh_excise || geom.bh_spin!=0. ||
      !p->prad->angular_fluxes || fabs(p->phydro->peos->eos_data.gamma-4./3.)>1.e-12)
    Kokkos::abort("Accretion requires fresh Schwarzschild radiation hydro with gamma=4/3");
  FillAccretion(pm,true);
  Kokkos::fence();
  timer=std::make_unique<Kokkos::Timer>();
}
}  // namespace
