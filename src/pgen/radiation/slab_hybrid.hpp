#ifndef PGEN_RADIATION_SLAB_HYBRID_HPP_
#define PGEN_RADIATION_SLAB_HYBRID_HPP_
// Host reference kernel for the isolated radiation/implicit slab problem.
// Flat space, c=1, elastic scattering. See LICENSE for terms.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace slab {
using Field = std::vector<double>;
using Mask = std::vector<int>;
constexpr double g = 0.29289321881345248, tol = 2.e-11;
enum class Mode { local, full, mixed, automatic };

struct Pair {
  double e=0., f=0.;
  Pair operator-(Pair b) const { return {e-b.e,f-b.f}; }
  double norm() const { return std::max(std::abs(e),std::abs(f)); }
};

struct Block {
  double a=0., b=0., c=0., d=0.;
  Pair operator*(Pair v) const { return {a*v.e+b*v.f,c*v.e+d*v.f}; }
  Block operator*(Block x) const {
    return {a*x.a+b*x.c,a*x.b+b*x.d,c*x.a+d*x.c,c*x.b+d*x.d};
  }
  Block operator-(Block x) const { return {a-x.a,b-x.b,c-x.c,d-x.d}; }
  Block inverse() const {
    double det=a*d-b*c;
    if (!(std::abs(det)>1.e-15)) throw std::runtime_error("Singular moment pivot");
    return {d/det,-b/det,-c/det,a/det};
  }
};

// Scalar tridiagonal factors, batched over angles. Missing rows split
// the spatial solve into independent contiguous intervals. The diagonal
// still includes the loss through both faces at each interval end.
struct Sweep {
  Field inv, upper, lower;
  Mask mask;
  double step=-1.;
  explicit Sweep(int count) : inv(count),upper(count),lower(count) {}

  void factor(double h, const Field &lo, const Field &diag, const Field &hi,
              const Mask &active, int m) {
    if (h==step && mask==active) return;
    step=h;
    mask=active;
    for (int i=0;i<static_cast<int>(mask.size());++i) if (mask[i]) {
      bool left=i && mask[i-1];
      for (int j=i*m;j<(i+1)*m;++j) {
        lower[j]=h*lo[j];
        double pivot=1.+h*diag[j]-(left ? lower[j]*upper[j-m] : 0.);
        if (!(pivot>0.)) throw std::runtime_error("Invalid angular pivot");
        inv[j]=1./pivot;
        upper[j]=inv[j]*h*hi[j];
      }
    }
  }

  void solve(Field &x, int m) const {
    int n=mask.size();
    for (int i=0;i<n;++i) if (mask[i]) {
      bool left=i && mask[i-1];
      for (int j=i*m;j<(i+1)*m;++j)
        x[j]=(x[j]-(left ? lower[j]*x[j-m] : 0.))*inv[j];
    }
    for (int i=n-2;i>=0;--i) if (mask[i] && mask[i+1]) {
      for (int j=i*m;j<(i+1)*m;++j) x[j]-=upper[j]*x[j+m];
    }
  }
};

struct Work {
  long isotropic=0, predictors=0, sweeps=0, rows=0, projections=0, restarts=0;
  long bypass=0, switches=0, failures=0;
};

struct Outer {
  int n,m;
  double dx,threshold,cutoff;
  Field mu,w,chi,lo,diag,hi,q,r,b,y,z;
  Mask all,active;
  Sweep predictor,angular;
  std::vector<Block> lower,inverse,upper;
  std::vector<Pair> u,correction;
  Work work;
  int cooldown=0, delay=4, count=0;
  double h=0., iso_step=-1., defect=0., unresolved=0.;
  bool vacuum=true;
  Outer(double width, Field dir, Field weights, Field opacity, double eta, double cut)
      : n(opacity.size()),m(dir.size()),dx(width),threshold(eta),cutoff(cut),
        mu(dir),w(weights),chi(opacity),lo(n*m),diag(n*m),hi(n*m),q(n*m,1.),
        r(n*m),b(n*m),y(n*m),z(n*m),all(n,1),active(n),predictor(n*m),
        angular(n*m),lower(n),inverse(n),upper(n),u(n),correction(n) {
    // S = I + h (streaming + loss). Open boundary load enters the RHS.
    for (int i=0;i<n;++i) {
      vacuum=vacuum && chi[i]==0.;
      for (int a=0;a<m;++a) {
        int j=i*m+a;
        double v=mu[a]/dx;
        diag[j]=chi[i]+(i==0 ? std::max(-v,0.) : 0.)+(i==n-1 ? std::max(v,0.) : 0.);
        if (i<n-1) {
          double t=20.*dx*std::min(chi[i],chi[i+1]);
          double nu=std::abs(v)/std::sqrt(1.+t*t);
          hi[j]=.5*(v-nu);
          lo[j+m]=-.5*(v+nu);
        }
      }
    }
    for (int j=m;j<n*m;++j) {
      diag[j-m]-=lo[j];
      diag[j]-=hi[j-m];
    }
  }

  Pair project(const Field &x, int i) const {
    Pair p;
    for (int a=0;a<m;++a) {
      double t=w[a]*x[i*m+a];
      p.e+=t;
      p.f+=mu[a]*t;
    }
    return p;
  }

  double lift(int i,int a,Pair p) const { return q[i*m+a]*p.e+3.*mu[a]*p.f; }

  // Form only the three 2x2 blocks per row of P A Q, then factor in place.
  // Q is a right inverse of P. The local scattering gain cancels the
  // energy loss in the projection. No angular matrix is assembled.
  Block block(int i,int k,const Field &coeff) const {
    Block t;
    for (int a=0;a<m;++a) {
      double v=h*w[a]*coeff[i*m+a], e=v*q[k*m+a], f=v*3.*mu[a];
      t.a+=e; t.b+=f; t.c+=mu[a]*e; t.d+=mu[a]*f;
    }
    return t;
  }

  void factor(bool iso) {
    if (iso && iso_step==h) return;
    iso_step=-1.;
    if (iso) std::fill(q.begin(),q.end(),1.);
    for (int i=0;i<n;++i) {
      Block d=block(i,i,diag);
      d.a+=1.-h*chi[i];
      d.d+=1.;
      if (i) {
        lower[i]=block(i,i-1,lo);
        d=d-lower[i]*upper[i-1];
      }
      inverse[i]=d.inverse();
      if (i+1<n) upper[i]=inverse[i]*block(i,i+1,hi);
    }
    if (iso) iso_step=h;
  }

  void moments(std::vector<Pair> &v) {
    ++work.projections;
    v[0]=inverse[0]*v[0];
    for (int i=1;i<n;++i) v[i]=inverse[i]*(v[i]-lower[i]*v[i-1]);
    for (int i=n-2;i>=0;--i) v[i]=v[i]-upper[i]*v[i+1];
  }

  void load(Field &x,const Field &incoming,double dt) const {
    for (int a=0;a<m;++a)
      x[(mu[a]>0. ? 0 : (n-1)*m)+a]+=dt*std::abs(mu[a])*incoming[a]/dx;
  }

  bool predict(const Field &old,const Field &incoming,double dt) {
    ++work.predictors;
    iso_step=-1.;
    for (int i=0;i<n;++i) {
      double gain=dt*chi[i]*project(old,i).e;
      for (int j=i*m;j<(i+1)*m;++j) q[j]=old[j]+gain;
    }
    load(q,incoming,dt);
    predictor.factor(dt,lo,diag,hi,all,m);
    predictor.solve(q,m);
    for (int i=0;i<n;++i) {
      Pair p=project(q,i);
      if (!(p.e>0.) || !std::isfinite(p.e)) return false;
      for (int a=0;a<m;++a) q[i*m+a]=(q[i*m+a]-3.*mu[a]*p.f)/p.e;
    }
    factor(false);
    return true;
  }

  // Passive cells keep only u during iteration. Evaluate their lifted
  // intensities on demand at the boundary of a kinetic interval.
  double value(const Field &x,int i,int a) const {
    return active[i] ? x[i*m+a] : lift(i,a,u[i]);
  }

  double residual(const Field &x,int i) {
    double gain=h*chi[i]*project(x,i).e;
    double peak=0.;
    for (int a=0;a<m;++a) {
      int j=i*m+a;
      double v=diag[j]*x[j];
      if (i) v+=lo[j]*value(x,i-1,a);
      if (i+1<n) v+=hi[j]*value(x,i+1,a);
      r[j]=b[j]-x[j]-h*v+gain;
      if (!std::isfinite(r[j])) throw std::runtime_error("Nonfinite angular residual");
      peak=std::max(peak,std::abs(r[j]));
    }
    return peak;
  }

  // S_KK delta = r_K. At active rows the new projected residual is
  // just the scattering gain. At passive rows it changes only across
  // adjacent active faces. This avoids a second global angular residual.
  void correct(Field &x) {
    angular.factor(h,lo,diag,hi,active,m);
    angular.solve(r,m);
    ++work.sweeps;
    work.rows+=count;
    for (int i=0;i<n;++i) {
      if (active[i]) {
        correction[i]={h*chi[i]*project(r,i).e,0.};
        for (int j=i*m;j<(i+1)*m;++j) x[j]+=r[j];
      } else {
        correction[i]={};
        bool left=i && active[i-1], right=i+1<n && active[i+1];
        if (left || right) for (int a=0;a<m;++a) {
          int j=i*m+a;
          double t=-h*w[a]*((left ? lo[j]*r[j-m] : 0.)+(right ? hi[j]*r[j+m] : 0.));
          correction[i].e+=t;
          correction[i].f+=mu[a]*t;
        }
      }
    }
    if (vacuum && count==n) return;
    moments(correction);
    for (int i=0;i<n;++i) {
      if (active[i]) {
        for (int a=0;a<m;++a) x[i*m+a]+=lift(i,a,correction[i]);
      } else {
        u[i].e+=correction[i].e;
        u[i].f+=correction[i].f;
      }
    }
  }

  // Check every passive cell before acceptance. Newly activated cells
  // start from the same reconstruction that produced their residual.
  bool stage(Field &x,const Field &guess,bool full,bool early) {
    double scale=1.e-14;
    for (double v:b) scale=std::max(scale,std::abs(v));
    double eps=tol*std::max(1.,scale);
    if (full) {
      x=guess;
    } else {
      for (int i=0;i<n;++i) u[i]=project(b,i);
      moments(u);
      for (int i=0;i<n;++i) for (int a=0;a<m;++a) x[i*m+a]=lift(i,a,u[i]);
    }
    for (int iter=0;iter<80;++iter) {
      double peak=0.;
      for (int i=0;i<n;++i) if (active[i]) peak=std::max(peak,residual(x,i));
      if (iter==0 || peak<=eps) {
        double rem=0.;
        for (int i=0;i<n;++i) if (!active[i]) {
          double low=0.,sc=std::max(1.e-14,scale*1.e-6);
          for (int a=0;a<m;++a) {
            int j=i*m+a;
            x[j]=lift(i,a,u[i]);
            low=std::min(low,x[j]);
            sc=std::max(sc,std::abs(b[j]));
          }
          double d=residual(x,i), eta=d/((1.+h*chi[i])*sc);
          if (eta>threshold || low < -1.e-13*scale) {
            active[i]=1;
            ++count;
            peak=std::max(peak,d);
          } else {
            rem=std::max(rem,eta);
          }
        }
        if (early && count>=cutoff*n) return false;
        if (peak<=eps) {
          double drift=0.;
          for (int i=0;i<n;++i) drift=std::max(drift,project(r,i).norm());
          if (drift>eps) return false;
          defect=std::max(defect,drift);
          unresolved=std::max(unresolved,rem);
          return true;
        }
      }
      if (peak>1.e6*std::max(1.,scale)) return false;
      correct(x);
    }
    return false;
  }

  bool stages(const Field &old,const Field &incoming,bool full,bool early) {
    for (int attempt=0;attempt<=n;++attempt) {
      defect=unresolved=0.;
      b=old;
      load(b,incoming,h);
      if (!stage(y,old,full,early)) return false;
      int first=count;
      for (int j=0;j<n*m;++j) b[j]=old[j]+(1.-g)/g*(y[j]-old[j]);
      load(b,incoming,h);
      if (!stage(z,y,full,early)) return false;
      if (count==first) return true;
      ++work.restarts;
    }
    return false;
  }

  // Light-step baseline. Explicit RK transport and diagonally implicit
  // scattering. The local solve preserves the zeroth moment exactly.
  void local(const Field &old,const Field &incoming,double dt) {
    if (dt>.25*dx) throw std::runtime_error("Explicit slab exceeds the study CFL");
    count=n;
    active=all;
    defect=unresolved=0.;
    auto scatter=[&](const Field &src,Field &dst) {
      for (int i=0;i<n;++i) {
        double d=g*dt*chi[i],gain=d*project(src,i).e;
        for (int j=i*m;j<(i+1)*m;++j) dst[j]=(src[j]+gain)/(1.+d);
      }
    };
    // Stage one is a pure source solve. Stage two uses the first
    // directional flux. Both contributions have equal final weights.
    scatter(old,y);
    for (int i=0;i<n;++i) {
      double e=project(y,i).e;
      for (int j=i*m;j<(i+1)*m;++j) {
        double t=(diag[j]-chi[i])*y[j]+(i ? lo[j]*y[j-m] : 0.)
                 +(i+1<n ? hi[j]*y[j+m] : 0.);
        double gain=chi[i]*(e-y[j]);
        b[j]=old[j]+dt*((1.-2.*g)*gain-t);
        z[j]=old[j]+.5*dt*(gain-t);
      }
    }
    load(b,incoming,dt);
    scatter(b,r);
    for (int i=0;i<n;++i) {
      double gain=chi[i]*project(r,i).e;
      for (int j=i*m;j<(i+1)*m;++j) {
        double loss=diag[j]*r[j]+(i ? lo[j]*r[j-m] : 0.)
                    +(i+1<n ? hi[j]*r[j+m] : 0.);
        z[j]+=.5*dt*(gain-loss);
      }
    }
    load(z,incoming,dt);
  }

  bool solve(const Field &old,const Field &incoming,double dt,Mode mode) {
    h=g*dt;
    bool automatic=mode==Mode::automatic;
    bool bypass=automatic && (vacuum || cooldown>0);
    if (bypass) ++work.bypass;
    if (mode!=Mode::full && !bypass) {
      std::fill(active.begin(),active.end(),0);
      active[0]=active[1]=1;
      count=2;
      // In the collision-dominated limit try the isotropic pressure
      // closure first. It must pass exactly the same angular defect test.
      bool thick=automatic && h*(*std::min_element(chi.begin(),chi.end()))>=4.;
      if (thick) {
        ++work.isotropic;
        factor(true);
      }
      if ((thick || predict(old,incoming,dt)) && stages(old,incoming,false,automatic)) {
        delay=4;
        return true;
      }
      ++work.switches;
      if (automatic) {
        cooldown=delay;
        delay=std::min(16,2*delay);
      }
    } else if (bypass && cooldown>0) {
      --cooldown;
    }
    count=n;
    active=all;
    factor(true);
    if (stages(old,incoming,true,false)) return true;
    ++work.failures;
    return false;
  }
};
}  // namespace slab
#endif
