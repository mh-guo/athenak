// Periodic relativistic radiation-fluid tests. See LICENSE for terms.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "radiation/radiation.hpp"
#include "radiation/implicit.hpp"
#include "pgen/pgen.hpp"
#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

#include "implicit_sample.hpp"
#include "implicit_slab.hpp"
#include "implicit_gr.hpp"
#include "implicit_atmosphere.hpp"

namespace {
std::unique_ptr<Kokkos::Timer> timer;

void Sample(Mesh *pm, const char *tag) {
  Kokkos::fence();
  auto *pack=pm->pmb_pack;
  auto *rad=pack->prad;
  auto *hyd=pack->phydro;
  auto *mhd=pack->pmhd;
  bool fluid=hyd || mhd;
  auto b=pm->mb_indcs;
  auto shape=pm->mesh_size;
  double volume=(shape.x1max-shape.x1min)*(shape.x2max-shape.x2min)
              *(shape.x3max-shape.x3min);
  auto dir=rad->nh_c.h_view;
  auto wt=rad->prgeo->solid_angles.h_view;
  auto rays=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rad->i0);
  auto u=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
      hyd ? hyd->u0 : (mhd ? mhd->u0 : rad->i0));
  auto w=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
      hyd ? hyd->w0 : (mhd ? mhd->w0 : rad->i0));
  constexpr int nf=13;
  double sum[nf*3]={}, minray=1.e99;
  for (int m=0; m<pack->nmb_thispack; ++m) {
    auto s=pack->pmb->mb_size.h_view(m);
    double dv=s.dx1*s.dx2*s.dx3/volume;
    for (int k=b.ks;k<=b.ke;++k) for (int j=b.js;j<=b.je;++j)
      for (int i=b.is;i<=b.ie;++i) {
        double x=CellCenterX(i-b.is,b.nx1,s.x1min,s.x1max);
        double vals[nf]={};
        vals[0]=1.;
        if (fluid) {
          vals[1]=u(m,IDN,k,j,i);
          vals[2]=-u(m,IEN,k,j,i);
          for (int a=1;a<4;++a) vals[2+a]=u(m,a,k,j,i);
          vals[6]=w(m,IEN,k,j,i);
          vals[7]=w(m,IVX,k,j,i);
          vals[12]=w(m,IDN,k,j,i);
        }
        for (int n=0;n<rad->prgeo->nangles;++n) {
          double val=-rays(m,n,k,j,i);
          if (!std::isfinite(val)) Kokkos::abort("Nonfinite ray diagnostic");
          minray=std::min(minray,4.*M_PI*val);
          for (int a=0;a<4;++a) vals[8+a]+=wt(n)*val*dir(n,a);
        }
        for (int a=0;a<nf;++a) {
          sum[3*a]+=dv*vals[a];
          sum[3*a+1]+=dv*vals[a]*cos(2.*M_PI*x);
          sum[3*a+2]-=dv*vals[a]*sin(2.*M_PI*x);
        }
      }
  }
  const auto stats = StageStats(rad);
  double high[5]={timer ? timer->seconds() : 0., stats.last_change, stats.peak_change,
                  -minray, -stats.minimum_ray};
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE,sum,nf*3,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE,high,5,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank==0) {
    std::cout << std::setprecision(17) << tag << " " << pm->time << " " << pm->ncycle
              << " " << pm->nmb_total;
    for (auto a: high) std::cout << " " << a;
    for (auto a: sum) std::cout << " " << a;
    std::cout << std::endl;
  }
}

void Finish(ParameterInput *pin, Mesh *pm) {
  Kokkos::fence();
  double elapsed=timer->seconds();
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE,&elapsed,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank==0) {
    std::cout << "SECONDS " << std::setprecision(17) << elapsed << std::endl;
  }
  if (auto &solver = pm->pmb_pack->prad->implicit) solver->ReportVet();
  Sample(pm,"ENDSTATE");
  if (pin->GetOrAddBoolean("problem","hybrid_dump",false)) WriteHybrid(pm,false);
}
}  // namespace

#include "implicit_bondi.hpp"

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  packet=pin->GetOrAddInteger("problem","packet",0);
  if (pin->DoesParameterExist("problem","slab")) {
    if (restart || packet) Kokkos::abort("The slab requires a fresh, independent start");
    slab::study=std::make_unique<slab::Study>();
    slab::study->init(pmy_mesh_,pin);
    pgen_final_func=slab::Study::finish;
    return;
  }
  if (packet==6) {
    sonic_radius=pin->GetOrAddReal("problem","sonic_radius",6.);
    if (!(sonic_radius>3.) || !std::isfinite(sonic_radius))
      Kokkos::abort("Michel sonic radius must be finite and greater than three");
    equatorial_uphi=pin->GetOrAddReal("problem","equatorial_uphi",0.);
    if (!std::isfinite(equatorial_uphi))
      Kokkos::abort("Equatorial angular momentum must be finite");
    user_bcs_func=AccretionBoundary;
    pgen_final_func=AccretionFinish;
    StartAccretion(pmy_mesh_,restart);
    return;
  }
  if (packet==5) {
    auto *block=pmy_mesh_->pmb_pack;
    auto geom=block->pcoord->coord_data;
    auto b=pmy_mesh_->mb_indcs;
    if (pmy_mesh_->nmb_total!=1 || !pmy_mesh_->three_d || !block->phydro ||
        !block->prad || geom.is_minkowski || geom.bh_spin!=0. || geom.bh_excise ||
        pmy_mesh_->mesh_size.x1min-b.ng*pmy_mesh_->mesh_size.dx1<=2.) {
      Kokkos::abort("Use the Schwarzschild exterior atmosphere setup");
    }
    user_bcs_func=BathBoundary;
    pgen_final_func=BathFinish;
    if (!restart) FillAtmosphere(pmy_mesh_,true);
    return;
  }
  if (packet) {
    center=pin->GetReal("problem","center");
    user_bcs_func=RadiationBoundary;
    pgen_final_func=PacketFinish;
    InitPacket(pmy_mesh_,restart);
    return;
  }
  auto *pack=pmy_mesh_->pmb_pack;
  auto *rad=pack->prad;
  if (!rad || !pack->pcoord->coord_data.is_minkowski || !pmy_mesh_->strictly_periodic) {
    Kokkos::abort("Use periodic Minkowski radiation for the material controls");
  }
  pgen_final_func=Finish;
  if (!restart) {
    auto *hyd=pack->phydro;
    auto *mhd=pack->pmhd;
    auto b=pmy_mesh_->mb_indcs;
    int nb=pack->nmb_thispack, nr=rad->prgeo->nangles;
    auto size=pack->pmb->mb_size.d_view;
    auto rays=rad->i0;
    auto dir=rad->nh_c.d_view;
    auto w=hyd ? hyd->w0 : (mhd ? mhd->w0 : rad->i0);
    Real gamma=hyd ? hyd->peos->eos_data.gamma : (mhd ? mhd->peos->eos_data.gamma : 5./3.);
    Real temp=pin->GetOrAddReal("problem","temp",.001);
    Real erad=pin->GetOrAddReal("problem","erad",.001);
    Real amp=pin->GetOrAddReal("problem","amp",0.);
    Real dr=pin->GetOrAddReal("problem","drho",0.);
    Real velocity=pin->GetOrAddReal("problem","velocity",0.);
    Real dipole=pin->GetOrAddReal("problem","dipole",0.);
    Real field=pin->GetOrAddReal("problem","field",0.);
    int sense=pin->GetOrAddInteger("problem","beam",0), pick=0;
    for (int n=1;n<nr;++n) {
      if (sense*rad->nh_c.h_view(n,1)>sense*rad->nh_c.h_view(pick,1)) pick=n;
    }
    int pulse=pin->GetOrAddInteger("problem","crossing",0);
    int plus=0,minus=0;
    for (int n=1;n<nr;++n) {
      if (rad->nh_c.h_view(n,1)>rad->nh_c.h_view(plus,1)) plus=n;
      if (rad->nh_c.h_view(n,1)<rad->nh_c.h_view(minus,1)) minus=n;
    }
    Real domega=rad->prgeo->solid_angles.h_view(pick);
    if (sense && (hyd || mhd)) Kokkos::abort("Use vacuum for the directed wave");
    bool fluid=hyd || mhd;
    par_for("initial_exchange",DevExeSpace(),0,nb-1,b.ks,b.ke,b.js,b.je,b.is,b.ie,
    KOKKOS_LAMBDA(int m,int k,int j,int i) {
      auto s=size(m);
      Real x=CellCenterX(i-b.is,b.nx1,s.x1min,s.x1max);
      Real mode=cos(2.*M_PI*x);
      Real rho=1.+dr*mode, lor=1./sqrt(1.-velocity*velocity);
      if (fluid) {
        w(m,IDN,k,j,i)=rho;
        w(m,IVX,k,j,i)=lor*velocity;
        w(m,IVY,k,j,i)=0.;
        w(m,IVZ,k,j,i)=0.;
        w(m,IEN,k,j,i)=temp*rho/(gamma-1.);
      }
      for (int n=0;n<nr;++n) {
        if (pulse==4) {
          rays(m,n,k,j,i)=-(erad+(n==plus ? amp : 0.))/(4.*M_PI);
          continue;
        }
        if (pulse) {
          Real y=CellCenterX(j-b.js,b.nx2,s.x2min,s.x2max);
          Real z=CellCenterX(k-b.ks,b.nx3,s.x3min,s.x3max);
          Real r2=SQR(x-.25+.125*dir(n,1))+SQR(y-.5+.125*dir(n,2))
                 +SQR(z-.5+.125*dir(n,3));
          bool lit=(n==plus && (pulse&1)) || (n==minus && (pulse&2));
          rays(m,n,k,j,i)=-(erad+(lit ? amp*exp(-.5*r2/SQR(.08)) : 0.))/(4.*M_PI);
          continue;
        }
        if (sense) {
          Real a=M_PI*s.dx1, avg=mode*sin(a)/a;
          rays(m,n,k,j,i)=n==pick ? -erad*(1.+amp*avg)/domega : 0.;
          continue;
        }
        Real mu=dir(n,1), d=lor*(1.-velocity*mu);
        rays(m,n,k,j,i)=-erad*(1.+amp*mode)*(1.+dipole*mu)/(4.*M_PI*SQR(SQR(d)));
      }
    });
    if (hyd) {
      hyd->peos->PrimToCons(w,hyd->u0,b.is,b.ie,b.js,b.je,b.ks,b.ke);
    } else if (mhd) {
      Kokkos::deep_copy(mhd->b0.x1f,0.);
      Kokkos::deep_copy(mhd->b0.x2f,0.);
      Kokkos::deep_copy(mhd->b0.x3f,field);
      auto bc=mhd->bcc0;
      par_for("initial_field",DevExeSpace(),0,nb-1,b.ks,b.ke,b.js,b.je,b.is,b.ie,
      KOKKOS_LAMBDA(int m,int k,int j,int i) {
        bc(m,IBX,k,j,i)=0.; bc(m,IBY,k,j,i)=0.; bc(m,IBZ,k,j,i)=field;
      });
      mhd->peos->PrimToCons(w,bc,mhd->u0,b.is,b.ie,b.js,b.je,b.ks,b.ke);
    }
  }
  Sample(pmy_mesh_,"BEGINSTATE");
  Kokkos::fence();
  timer=std::make_unique<Kokkos::Timer>();
}
