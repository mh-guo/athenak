// Rank-local, full-field diagnostics for opt-in three-dimensional tests.
// The reader sorts by physical position before cross-rank comparisons.
#include <fstream>
#include <vector>
namespace {
radiation::StageDiagnostics StageStats(const radiation::Radiation *rad) {
  return rad->implicit ? rad->implicit->diagnostics : radiation::StageDiagnostics{};
}

void WriteHybrid(Mesh *pm,bool material) {
  auto *pack=pm->pmb_pack;
  auto *rad=pack->prad;
  auto b=pm->mb_indcs;
  auto q=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rad->i0);
  const auto &solver = rad->implicit;
  const bool hybrid = solver && solver->hybrid.enabled;
  const bool absorber = hybrid && solver->hybrid.absorber>0.;
  using Aux = radiation::ImplicitTransport;
  DvceArray5D<Real>::HostMirror flags;
  if (hybrid) flags = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),solver->aux);
  auto w=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
      material ? pack->phydro->w0 : rad->i0);
  auto tet=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rad->tet_c);
  int nr=rad->prgeo->nangles;
  std::ofstream out("field."+std::to_string(global_variable::my_rank),std::ios::binary);
  std::vector<double> row(6+nr+(material ? 6 : 0));
  double sink=0.;
  for (int m=0;m<pack->nmb_thispack;++m) {
    auto s=pack->pmb->mb_size.h_view(m);
    for (int k=b.ks;k<=b.ke;++k) for (int j=b.js;j<=b.je;++j)
      for (int i=b.is;i<=b.ie;++i) {
        row[0]=CellCenterX(i-b.is,b.nx1,s.x1min,s.x1max);
        row[1]=CellCenterX(j-b.js,b.nx2,s.x2min,s.x2max);
        row[2]=CellCenterX(k-b.ks,b.nx3,s.x3min,s.x3max);
        row[3]=s.dx1*s.dx2*s.dx3;
        if (absorber) sink+=row[3]*flags(m,Aux::Absorbed,k,j,i);
        row[4]=hybrid ? flags(m,Aux::Region,k,j,i) : 1.;
        row[5]=hybrid ? flags(m,Aux::Defect,k,j,i) : 0.;
        for (int n=0;n<nr;++n) row[6+n]=-4.*M_PI*q(m,n,k,j,i);
        if (material) for (int v=0;v<5;++v) row[6+nr+v]=w(m,v,k,j,i);
        if (material) {
          // Signed radial Killing energy flux in the coordinate frame.
          double flux=0.,radius=sqrt(SQR(row[0])+SQR(row[1])+SQR(row[2]));
          for (int n=0;n<nr;++n) {
            double proj=0.;
            for (int l=1;l<4;++l) for (int a=0;a<4;++a)
              proj+=row[l-1]*rad->nh_c.h_view(n,a)*tet(m,a,l,k,j,i);
            flux-=rad->prgeo->solid_angles.h_view(n)*q(m,n,k,j,i)*proj;
          }
          row[11+nr]=flux/(radius*tet(m,0,0,k,j,i));
        }
        out.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(double));
      }
  }
  if (absorber) {
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE,&sink,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
#endif
    if (global_variable::my_rank==0) std::cout << "ABSORBED " << std::setprecision(17)
                                               << sink << std::endl;
  }
  if (!out.flush()) Kokkos::abort("Hybrid sample write failed");
  if (global_variable::my_rank==0) {
    std::ofstream rays("angles");
    rays << std::setprecision(17);
    for (int n=0;n<nr;++n) {
      for (int j=1;j<=3;++j) rays << rad->nh_c.h_view(n,j) << " ";
      rays << rad->prgeo->solid_angles.h_view(n)/(4.*M_PI) << "\n";
    }
  }
}
}  // namespace
