// Single-block grey packet and collisionless Killing equilibrium controls.
// Included only by the radiation/implicit test generator.
namespace {
int packet;
int ray;
Real center;

void RadiationBoundary(Mesh *pm) {
  auto b=pm->mb_indcs;
  auto *rad=pm->pmb_pack->prad;
  auto u=rad->i0;
  auto dir=rad->nh_c.d_view;
  auto cov=rad->tetcov_c, tet=rad->tet_c;
  bool equilibrium=packet==3;
  par_for("analytic_ghost",DevExeSpace(),0,rad->prgeo->nangles-1,0,b.ke+b.ng,
          0,b.je+b.ng,0,b.ie+b.ng,KOKKOS_LAMBDA(int n,int k,int j,int i) {
    if (i>=b.is && i<=b.ie && j>=b.js && j<=b.je && k>=b.ks && k<=b.ke) return;
    Real t=0.;
    for (int a=0;a<4;++a) t+=dir(n,a)*cov(0,a,0,k,j,i);
    u(0,n,k,j,i)=equilibrium ? tet(0,0,0,k,j,i)/(t*t*t) : 0.;
  });
}

void PacketState(Mesh *pm, const char *label) {
  auto *pack=pm->pmb_pack;
  auto *rad=pack->prad;
  auto b=pm->mb_indcs;
  auto s=pm->mesh_size;
  auto dir=rad->nh_c.h_view;
  auto w=rad->prgeo->solid_angles.h_view;
  auto u=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rad->i0);
  auto cov=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rad->tetcov_c);
  auto tet=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rad->tet_c);
  auto mask=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pack->pcoord->excision_floor);
  bool cut=pack->pcoord->coord_data.bh_excise;
  double energy=0.,xbar=0.,ybar=0.,zbar=0.,normal=0.,r2=0.;
  double negative=0.,inside=0.,error=0.,norm=0.;
  for (int k=b.ks;k<=b.ke;++k) for (int j=b.js;j<=b.je;++j)
    for (int i=b.is;i<=b.ie;++i) {
      double x=CellCenterX(i-b.is,b.nx1,s.x1min,s.x1max);
      double y=CellCenterX(j-b.js,b.nx2,s.x2min,s.x2max);
      double z=CellCenterX(k-b.ks,b.nx3,s.x3min,s.x3max);
      for (int n=0;n<rad->prgeo->nangles;++n) {
        double t=0.;
        for (int a=0;a<4;++a) t+=dir(n,a)*cov(0,a,0,k,j,i);
        double val=u(0,n,k,j,i);
        if (!std::isfinite(val)) Kokkos::abort("Nonfinite GR sample");
        double e=-w(n)*val*s.dx1*s.dx2*s.dx3;
        if (cut && mask(0,k,j,i)) inside+=fabs(e);
        energy+=e;
        xbar+=x*e; ybar+=y*e; zbar+=z*e;
        r2+=e*(x*x+y*y+z*z);
        if (fabs(t)>1.e-14) normal-=e/t;
        if (val*t<0.) negative+=fabs(e);
        if (packet==3) {
          double ref=tet(0,0,0,k,j,i)/(t*t*t);
          error+=w(n)*fabs(val-ref);
          norm+=w(n)*fabs(ref);
        }
      }
    }
  std::cout << std::setprecision(17) << label << " " << pm->time << " " << pm->ncycle
            << " " << energy << " " << xbar/energy << " " << ybar/energy << " "
            << zbar/energy << " " << normal/energy << " " << r2/energy << " "
            << negative << " " << inside << " " << (norm>0. ? error/norm : 0.)
            << " " << StageStats(rad).peak_change << " " << dir(ray,1) << " " << dir(ray,2)
            << " " << dir(ray,3) << std::endl;
}

void PacketFinish(ParameterInput *, Mesh *pm) {
  PacketState(pm,"FINALGR");
}

void InitPacket(Mesh *pm, bool restart) {
  auto *pack=pm->pmb_pack;
  auto *rad=pack->prad;
  if (pm->nmb_total!=1 || !pm->three_d || pack->phydro || pack->pmhd || !rad ||
      packet<1 || packet>4) Kokkos::abort("Invalid GR packet setup");
  auto b=pm->mb_indcs;
  auto s=pm->mesh_size;
  auto dir=rad->nh_c.h_view;
  int nr=rad->prgeo->nangles;
  ray=0;
  int axis=packet==2 ? 2 : 1;
  for (int n=1;n<nr;++n) {
    if (packet==4 ? dir(n,axis)<dir(ray,axis) : dir(n,axis)>dir(ray,axis)) ray=n;
  }
  if (!restart) {
    auto u=rad->i0;
    auto nh=rad->nh_c.d_view;
    auto cov=rad->tetcov_c, tet=rad->tet_c;
    auto exc=pack->pcoord->excision_floor;
    bool cut=pack->pcoord->coord_data.bh_excise;
    bool equilibrium=packet==3;
    int beam=ray;
    Real xc=center, floor=rad->n_0_floor;
    par_for("init_packet",DevExeSpace(),0,nr-1,b.ks,b.ke,b.js,b.je,b.is,b.ie,
    KOKKOS_LAMBDA(int n,int k,int j,int i) {
      Real x=CellCenterX(i-b.is,b.nx1,s.x1min,s.x1max);
      Real y=CellCenterX(j-b.js,b.nx2,s.x2min,s.x2max);
      Real z=CellCenterX(k-b.ks,b.nx3,s.x3min,s.x3max);
      Real t=0.;
      for (int a=0;a<4;++a) t+=nh(n,a)*cov(0,a,0,k,j,i);
      Real r2=SQR(x-xc)+SQR(y)+SQR(z);
      // Gaussian in coordinate Killing energy. A single angular ordinate
      // makes it possible to trace exactly the same launch numerically.
      u(0,n,k,j,i)=equilibrium ? tet(0,0,0,k,j,i)/(t*t*t) :
          ((n==beam && r2<=1.) ? -exp(-.5*r2/SQR(.20)) : 0.);
      if (cut && (exc(0,k,j,i) || fabs(t)<floor)) u(0,n,k,j,i)=0.;
    });
  }
  PacketState(pm,"INITIALGR");
}
}  // namespace
