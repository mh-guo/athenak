#ifndef PGEN_RADIATION_IMPLICIT_SLAB_HPP_
#define PGEN_RADIATION_IMPLICIT_SLAB_HPP_
// Isolated two-domain host experiment on one native AthenaK mesh block.
#include <chrono>
#include <fstream>
#include <string>
#include "slab_hybrid.hpp"

namespace slab {
using Clock = std::chrono::steady_clock;
struct Study {
  std::unique_ptr<Outer> s;
  Mode mode;
  int steps=0,rejects=0,guards=0;
  long kinetic=0;
  bool dump,local=false;
  double bath,energy=0.,momentum=0.,impulse=0.,minimum=1.e99,defect=0.,eta=0.;
  double outer_seconds=0.,total_seconds=0.;
  Field left,right,next,incoming,outgoing,buf,tmp;
  Field schedule;
  std::vector<Mask> masks;

  void init(Mesh *pm,ParameterInput *pin) {
    auto *pack=pm->pmb_pack;
    auto *rad=pack->prad;
    auto b=pm->mb_indcs;
    auto box=pm->mesh_size;
    if (!rad || pm->multi_d || pm->multilevel || pm->nmb_total!=1 ||
        pack->phydro || pack->pmhd || !pack->pcoord->coord_data.is_minkowski ||
        rad->angular_fluxes || !rad->implicit || rad->implicit->passes!=1 ||
        rad->implicit->moment_passes ||
        pm->mesh_bcs[0]!=BoundaryFlag::outflow || pm->mesh_bcs[1]!=BoundaryFlag::outflow ||
        box.x1min!=-.5 || box.x1max!=.5 || b.nx1%2 || b.nx1<8 || sizeof(Real)!=8)
      Kokkos::abort("Slab needs a single 1D double precision flat radiation block on [-.5,.5]");
    auto method=pin->GetString("problem","slab");
    if (method=="local") mode=Mode::local;
    else if (method=="full") mode=Mode::full;
    else if (method=="mixed") mode=Mode::mixed;
    else if (method=="auto") mode=Mode::automatic;
    else Kokkos::abort("Unknown slab solver");
    auto pulse=pin->GetString("problem","pulse");
    if (pulse!="cross" && pulse!="dark" && pulse!="bath") Kokkos::abort("Unknown pulse");
    bath=pulse=="dark" ? .001 : (pulse=="bath" ? 1. : .5);
    auto profile=pin->GetString("problem","profile");
    double threshold=pin->GetOrAddReal("problem","eta",1.e-4);
    double cutoff=pin->GetOrAddReal("problem","cutoff",.35);
    if (!(threshold>=0. && std::isfinite(threshold) && cutoff>0. && cutoff<=1.))
      Kokkos::abort("Invalid slab thresholds");
    dump=pin->GetOrAddBoolean("problem","dump",false);
    int n=b.nx1/2,m=rad->prgeo->nangles;
    Field mu(m),w(m),chi(n);
    double dx=box.dx1;
    Pair quad;
    double pressure=0.;
    for (int a=0;a<m;++a) {
      mu[a]=rad->nh_c.h_view(a,1);
      w[a]=rad->prgeo->solid_angles.h_view(a)/(4.*M_PI);
      quad.e+=w[a];
      quad.f+=w[a]*mu[a];
      pressure+=w[a]*mu[a]*mu[a];
    }
    if ((quad-Pair{1.,0.}).norm()>1.e-12 || std::abs(3.*pressure-1.)>1.e-12)
      Kokkos::abort("Slab quadrature failed");
    for (int i=0;i<n;++i) {
      double x=(i+.5)*dx;
      if (profile=="thin") chi[i]=0.;
      else if (profile=="thick") chi[i]=16.;
      else if (profile=="ramp") chi[i]=std::clamp(std::pow(10.,24.*(x-.2)),1.e-4,16.);
      else if (profile=="shelf") chi[i]=(x<.0625 ? .001 : 16.);
      else if (profile=="warm") chi[i]=.2;
      else if (profile=="jump") chi[i]=(x<.25 ? .001 : 16.);
      else Kokkos::abort("Unknown slab opacity");
      chi[i]/=dx;
    }
    s=std::make_unique<Outer>(dx,mu,w,chi,threshold,cutoff);
    left.resize(n*m); right.resize(n*m); next.resize(n*m);
    incoming.resize(m); outgoing.resize(m); buf.resize(n+1); tmp.resize(n+1);
    int pos=std::max_element(mu.begin(),mu.end())-mu.begin();
    int neg=std::min_element(mu.begin(),mu.end())-mu.begin();
    auto field=Kokkos::create_mirror_view(rad->i0);
    Kokkos::deep_copy(field,0.);
    for (int i=0;i<2*n;++i) for (int a=0;a<m;++a) {
      double x=-.5+(i+.5)*dx, v=bath;
      if (pulse!="bath" && (a==pos || a==neg)) {
        double d=(x+(a==pos ? .17 : -.17))/.047;
        v+=std::exp(-.5*d*d);
      }
      field(0,a,b.ks,b.js,b.is+i)=-v/(4.*M_PI);
    }
    Kokkos::deep_copy(rad->i0,field);
    rad->implicit->slab_step=advance;
  }

  double average(int j) const {
    return local ? .5*(s->y[j]+s->r[j]) : (1.-g)*s->y[j]+g*s->z[j];
  }

  // The vacuum halves decouple. Index zero is the upstream ghost for
  // either propagation direction. Use both RK stages for the mean trace.
  void half(bool positive,double dt) {
    int n=s->n,m=s->m;
    int ticks=std::max(1,static_cast<int>(std::ceil(4.*dt/s->dx)));
    for (int a=0;a<m;++a) if ((s->mu[a]>0.)==positive) {
      double c=std::abs(s->mu[a])*dt/(ticks*s->dx);
      auto index=[&](int i) {return (positive ? i-1 : n-i)*m+a;};
      for (int i=1;i<=n;++i) buf[i]=left[index(i)];
      tmp[0]=buf[0]=positive ? bath : average(a);
      double sum=0.;
      for (int k=0;k<ticks;++k) {
        for (int i=1;i<=n;++i) tmp[i]=buf[i]+c*(buf[i-1]-buf[i]);
        sum+=buf[n]+tmp[n];
        for (int i=1;i<=n;++i)
          buf[i]=.5*(buf[i]+tmp[i]+c*(tmp[i-1]-tmp[i]));
      }
      for (int i=1;i<=n;++i) next[index(i)]=buf[i];
      outgoing[a]=sum/(2*ticks);
      if (positive) incoming[a]=outgoing[a];
    }
  }

  bool trial(double dt) {
    std::fill(incoming.begin(),incoming.end(),bath);
    half(true,dt);
    auto start=Clock::now();
    bool ok=true;
    if (local) s->local(right,incoming,dt);
    else ok=s->solve(right,incoming,dt,mode);
    outer_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    if (!ok) return false;
    double low=1.e99;
    // A positive endpoint can be so depleted that even the next
    // infinitesimal steps approach zero with a negative derivative.
    // Test a short extrapolation using the last SDIRK stage derivative.
    // This is a retry indicator, never an update or an intensity floor.
    double probe=local ? 0. : std::min(dt,.125*s->dx)/s->h;
    bool endangered=false;
    for (int j=0;j<s->n*s->m;++j) {
      low=std::min({low,s->y[j],s->z[j]});
      if (local) low=std::min(low,s->r[j]);
      else if (s->z[j]<.05*right[j] && s->z[j]+probe*(s->z[j]-s->b[j]) < -1.e-12)
        endangered=true;
    }
    if (low < -1.e-12) return false;
    if (endangered) {
      ++guards;
      return false;
    }
    half(false,dt);
    int n=s->n,m=s->m;
    double de=0.,df=0.,dp=0.;
    for (int a=0;a<m;++a) {
      double v=s->mu[a],w=s->w[a],net=0.,force=0.;
      for (int i=0;i<n;++i) {
        int j=i*m+a;
        low=std::min(low,next[j]);
        net+=(next[j]-left[j])+(s->z[j]-right[j]);
        force+=s->chi[i]*average(j);
      }
      int last=(n-1)*m+a;
      double ext=v>0. ? bath-average(last) : outgoing[a]-bath;
      double err=w*(s->dx*net-dt*v*ext);
      de+=err;
      df+=v*err;
      dp+=dt*s->dx*w*v*force;
    }
    if (!std::isfinite(de+df+dp) || low < -1.e-12) Kokkos::abort("Invalid slab state");
    energy+=std::abs(de);
    momentum+=std::abs(df+dp);
    impulse+=dp;
    minimum=std::min(minimum,low);
    defect=std::max(defect,s->defect);
    eta=std::max(eta,s->unresolved);
    kinetic+=s->count;
    ++steps;
    if (dump) {
      schedule.push_back(dt);
      masks.push_back(s->active);
    }
    left.swap(next);
    right.swap(s->z);
    return true;
  }

  void interval(double dt,int depth=0) {
    if (trial(dt)) return;
    if (++rejects>10000 || depth>=16) Kokkos::abort("Slab timestep rejection limit");
    interval(.5*dt,depth+1);
    interval(.5*dt,depth+1);
  }

  void update(Mesh *pm) {
    auto start=Clock::now();
    auto rays=pm->pmb_pack->prad->i0;
    auto view=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rays);
    auto b=pm->mb_indcs;
    for (int a=0;a<s->m;++a) for (int i=0;i<s->n;++i) {
      left[i*s->m+a]=-4.*M_PI*view(0,a,b.ks,b.js,b.is+i);
      right[i*s->m+a]=-4.*M_PI*view(0,a,b.ks,b.js,b.is+s->n+i);
    }
    // Choose once per parent step. A rejected implicit step must replay
    // its own discretization even if it shrinks below the local CFL.
    local=mode==Mode::local || (mode==Mode::automatic && pm->dt<=.25*s->dx);
    interval(pm->dt);
    for (int a=0;a<s->m;++a) for (int i=0;i<s->n;++i) {
      view(0,a,b.ks,b.js,b.is+i)=-left[i*s->m+a]/(4.*M_PI);
      view(0,a,b.ks,b.js,b.is+s->n+i)=-right[i*s->m+a]/(4.*M_PI);
    }
    Kokkos::deep_copy(rays,view);
    Kokkos::fence();
    total_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
  }

  static void advance(Mesh *);
  static void finish(ParameterInput *,Mesh *);
};

static std::unique_ptr<Study> study;
void Study::advance(Mesh *pm) { study->update(pm); }

void Study::finish(ParameterInput *,Mesh *pm) {
  auto &d=*study;
  auto &s=*d.s;
  auto w=s.work;
  if (!d.steps) Kokkos::abort("Slab did not advance");
  std::cout << std::setprecision(17) << "SLAB " << pm->time << " " << pm->ncycle
            << " " << s.m << " " << d.steps << " " << d.rejects
            << " " << d.guards << " " << d.energy << " " << d.momentum << " " << d.impulse
            << " " << d.minimum << " " << d.defect << " " << d.eta
            << " " << double(d.kinetic)/(s.n*d.steps)
            << " " << w.isotropic << " " << w.predictors << " " << w.sweeps << " " << w.rows
            << " " << w.projections << " " << w.restarts << " " << w.bypass
            << " " << w.switches << " " << w.failures
            << " " << d.outer_seconds << " " << d.total_seconds << std::endl;
  if (d.dump) {
    std::ofstream out("slab.dat");
    out << std::setprecision(17);
    for (int a=0;a<s.m;++a) out << s.mu[a] << " " << s.w[a] << "\n";
    for (int k=0;k<d.steps;++k) {
      out << d.schedule[k];
      for (int v:d.masks[k]) out << " " << v;
      out << "\n";
    }
    auto b=pm->mb_indcs;
    auto view=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pm->pmb_pack->prad->i0);
    for (int i=0;i<2*s.n;++i) {
      for (int a=0;a<s.m;++a) out << -4.*M_PI*view(0,a,b.ks,b.js,b.is+i) << " ";
      out << "\n";
    }
    if (!out.flush()) Kokkos::abort("Cannot write slab diagnostic");
  }
  study.reset();
}
}  // namespace slab
#endif
