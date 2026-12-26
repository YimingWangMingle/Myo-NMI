// 24 real integration steps. MuJoCo computes kinematics at the left boundary
// of mj_step. Include the last right boundary in the safety maxima too.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
using std::abs;
static double gap(const mjModel *m,const mjData *d,int eq){
    double p[3],q[3];
    int b=m->eq_obj1id[eq], c=m->eq_obj2id[eq];
    auto *anchor=m->eq_data+mjNEQDATA*eq;
    mju_mulMatVec3(p,d->xmat+9*b,anchor);
    mju_mulMatVec3(q,d->xmat+9*c,anchor+3);
    mju_addTo3(p,d->xpos+3*b);
    mju_addTo3(q,d->xpos+3*c);
    return 1000*mju_dist3(p,q);
}
// ids = pelvis height, two connects, two motor ids, two hinge ids, two sliders
// out = min height, gaps RL, signed peak torque RL, max limit excursion,
// max |slide| RL, sum activation^2 mean, positive/negative mechanical work
static int integrate(const mjModel *m,mjData *d,int *ids,double *out,double *trace,int stride){
    std::fill(out,out+11,0.);
    out[0]=d->qpos[ids[0]];
    int n=0;
    for(int k=0;k<=24;k++){
        double t=d->time;
        const bool last=k==24 || (n && out[0]<.70);
        if(last) mj_forward(m,d);
        else { mj_step(m,d); n++; }
        double *row=trace ? trace+stride*k : nullptr;
        if(row && !last) {row[0]=t;row[1]=d->qpos[ids[0]];}
        out[0]=std::min(out[0],d->qpos[ids[0]]);
        for(int j=0;ids[1]>=0 && j<2;j++){
            double g=gap(m,d,ids[1+j]);
            out[1+j]=std::max(out[1+j],g);
            int a=ids[3+j], hinge=ids[5+j], s=ids[7+j];
            double slide=d->qpos[m->jnt_qposadr[s]];
            out[6+j]=std::max(out[6+j],abs(slide));
            double q=d->qpos[m->jnt_qposadr[hinge]];
            out[5]=std::max({out[5],q-m->jnt_range[2*hinge+1],m->jnt_range[2*hinge]-q});
            if(last)continue;
            double torque=d->actuator_force[a]*m->actuator_gear[6*a];
            double w=d->actuator_force[a]*d->actuator_velocity[a]*m->opt.timestep;
            out[w>0 ? 9:10]+=w;
            if(abs(torque)>abs(out[3+j]))out[3+j]=torque;
            if(row){row[2+j]=g; row[4+j]=torque; row[6+j]=slide; row[8+j]=q;
                row[10+j]=d->actuator_velocity[a]; row[12+j]=w;}
        }
        if(last)break;
        double act2=mju_dot(d->act,d->act,26);
        out[8]+=act2;
        if(row && stride==68)mju_copy(row+42,d->act,26);
        if(row){row[14]=act2;row[15]=d->ncon;mju_copy(row+16,d->actuator_force,26);}
    }
    out[8]/=n;
    return n;
}

extern "C" int interval(const mjModel *m,mjData *d,int *ids,double *out,double *trace){
    return integrate(m,d,ids,out,trace,42);
}
extern "C" int interval_full(const mjModel *m,mjData *d,int *ids,double *out,double *trace){
    return integrate(m,d,ids,out,trace,68);
}
