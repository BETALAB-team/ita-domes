"""Batched native 1C balances with reusable affine system operators.

The operators are the same fixed-load/setpoint equations as sensible_1c.
Each gain value retains its own temperature and humidity state and HVAC mode.
No interpolation of heating/cooling demand is performed.
"""
import numpy as np
from numba import njit,prange
from funcs.sensible_1c import _fixed_load,_temperature_setpoint,_design_cooling

MONTH_STARTS=np.r_[0,np.cumsum([31,28,31,30,31,30,31,31,30,31,30])*24].astype(np.int64)
MONTH_INDEX=np.repeat(np.arange(12),np.array([31,28,31,30,31,30,31,31,30,31,30,31])*24)
SAT_TEMPERATURES=np.arange(-80.,101.)
SAT_PRESSURE=np.where(SAT_TEMPERATURES<0,
    610.5*np.exp(21.875*SAT_TEMPERATURES/(265.5+SAT_TEMPERATURES)),
    610.5*np.exp(17.269*SAT_TEMPERATURES/(237.3+SAT_TEMPERATURES)))


@njit(cache=True)
def operators(prepared,people,profile,heat,cool):
    ext,rate,cp,solar,mf,sf,constants,hs,cs,ds,ua=prepared
    is_,win,ms,em,ac,mc=constants
    mass=mc+em+ms;surface=is_+win+ms-ms*ms/mass
    state=np.empty((3,2,2,2))
    cap=np.empty((2,2,2))
    for flag in range(2):
        inf=rate*(5. if flag else .3)*cp;air=is_+inf+ac
        state[0,flag,:,0]=_fixed_load(-ac,0.,0.,is_,ms,mass,surface,air)
        state[0,flag,:,1]=_fixed_load(0.,0.,-mc,is_,ms,mass,surface,air)
        for mode,sigma in ((1,hs),(2,cs)):
            state[mode,flag,:,0]=_temperature_setpoint(-ac,0.,0.,is_,ms,mass,surface,sigma[0],sigma[1])
            state[mode,flag,:,1]=_temperature_setpoint(0.,0.,-mc,is_,ms,mass,surface,sigma[0],sigma[1])
            cap[mode-1,flag,:]=_fixed_load(-sigma[1],0.,0.,is_,ms,mass,surface,air)
    base=np.empty((5,2,ext.size));gain=np.empty_like(base)
    infiltration=np.empty(ext.size);flags=np.empty(ext.size,dtype=np.int64)
    for t in range(ext.size):
        flag=int(ext[t]>24. and cool[t]>30.);flags[t]=flag
        e=ext[t];inf=rate*(5. if flag else .3)*cp;infiltration[t]=inf;air=is_+inf+ac
        ia=.7*people[t];rad=.3*people[t]+solar[t];st=sf*rad;pm=mf*rad
        iga=(.99*.8)*profile[t];rga=(.99*.2)*profile[t];sga=sf*rga;mga=mf*rga
        base[0,:,t]=_fixed_load(-inf*e-ia,-.5*st-win*e,-em*e-pm,is_,ms,mass,surface,air)
        gain[0,:,t]=_fixed_load(-iga,-.5*sga,-mga,is_,ms,mass,surface,air)
        for mode,sigma,target in ((1,hs,heat[t]),(2,cs,cool[t])):
            base[mode,:,t]=_temperature_setpoint(inf*(target-e)-ia+is_*target+ac*target,
                -is_*target-st-win*e,-em*e-pm,is_,ms,mass,surface,sigma[0],sigma[1])
            gain[mode,:,t]=_temperature_setpoint(-iga,-sga,-mga,is_,ms,mass,surface,sigma[0],sigma[1])
            base[mode+2,:,t]=_fixed_load(-inf*e-ia,-st*sigma[0]-win*e,-em*e-pm,is_,ms,mass,surface,air)
            gain[mode+2,:,t]=_fixed_load(-iga,-sga*sigma[0],-mga,is_,ms,mass,surface,air)
    difference=20.-(ext.min()-15.)
    pmax=ua*difference+infiltration.max()*difference
    return state,cap,base,gain,infiltration,flags,pmax


@njit(cache=True,parallel=True)
def sweep(prepared,people,profile,heat,cool,gains,weights,humidity,pressure,volume,
          start,stop,warmup,time_step,native_humidity):
    state,cap,base,gain,infiltration,flags,pmax=operators(prepared,people,profile,heat,cool)
    ext,rate,cp,solar,mf,sf,constants,hs,cs,ds,ua=prepared
    output=np.zeros((len(gains),12,4))
    for i in prange(len(gains)):
        scalar=gains[i]
        appliance=profile*scalar
        ia=.7*people+(.99*.8)*appliance
        rad=.3*people+(.99*.2)*appliance+solar
        pmin=_design_cooling(ext,infiltration,ia,sf*rad,mf*rad,cool.min(),24,*constants,ds)
        ta=15.;tm=15.;water=.0105
        storage=1.2*volume/time_step
        for t in range(start-warmup,stop):
            flag=flags[t]
            new_ta=state[0,flag,0,0]*ta+state[0,flag,0,1]*tm+base[0,0,t]+gain[0,0,t]*scalar
            new_tm=state[0,flag,1,0]*ta+state[0,flag,1,1]*tm+base[0,1,t]+gain[0,1,t]*scalar
            power=0.
            if new_ta<heat[t]:
                power=state[1,flag,0,0]*ta+state[1,flag,0,1]*tm+base[1,0,t]+gain[1,0,t]*scalar
                new_tm=state[1,flag,1,0]*ta+state[1,flag,1,1]*tm+base[1,1,t]+gain[1,1,t]*scalar
                new_ta=heat[t]
                if power>pmax:
                    power=pmax
                    new_ta=state[0,flag,0,0]*ta+state[0,flag,0,1]*tm+base[3,0,t]+gain[3,0,t]*scalar+cap[0,flag,0]*power
                    new_tm=state[0,flag,1,0]*ta+state[0,flag,1,1]*tm+base[3,1,t]+gain[3,1,t]*scalar+cap[0,flag,1]*power
            if new_ta>cool[t]:
                power=state[2,flag,0,0]*ta+state[2,flag,0,1]*tm+base[2,0,t]+gain[2,0,t]*scalar
                new_tm=state[2,flag,1,0]*ta+state[2,flag,1,1]*tm+base[2,1,t]+gain[2,1,t]*scalar
                new_ta=cool[t]
                if power<pmin:
                    power=pmin
                    new_ta=state[0,flag,0,0]*ta+state[0,flag,0,1]*tm+base[4,0,t]+gain[4,0,t]*scalar+cap[1,flag,0]*power
                    new_tm=state[0,flag,1,0]*ta+state[0,flag,1,1]*tm+base[4,1,t]+gain[4,1,t]*scalar+cap[1,flag,1]*power
            latent=0.
            if native_humidity:
                flow=infiltration[t]/1000.
                previous_water=water
                unconditioned=(flow*humidity[t]+storage*previous_water)/(flow+storage)
                vapour=pressure[t]*unconditioned/(.622+unconditioned)
                floor=int(np.floor(new_ta))
                # This bound only skips exp() when the original RH is safely
                # inside [0,1]. The original equation handles every other case.
                safe=unconditioned>=0. and floor>=-80 and floor<=100
                if safe:safe=vapour<SAT_PRESSURE[floor+80]*(1-1e-12)
                water=unconditioned
                if not safe:
                    sat=610.5*np.exp(21.875*new_ta/(265.5+new_ta)) if new_ta<0 else 610.5*np.exp(17.269*new_ta/(237.3+new_ta))
                    rh=vapour/sat
                    if rh<0 or rh>1:
                        target=0. if rh<0 else .622*sat/(pressure[t]-sat)
                        latent=-(flow*(humidity[t]-target)-storage*(target-previous_water))*(2501000.+1875.*new_ta)
                        water=target
            ta,tm=new_ta,new_tm
            if t>=start:
                month=MONTH_INDEX[t-start]
                positive=max(power,0.)
                output[i,month,0]+=positive*weights[t,0]
                output[i,month,1]+=positive*weights[t,1]
                output[i,month,2]+=(positive*weights[t,2] if native_humidity else max(-power,0.)*weights[t,2])
                output[i,month,3]+=2*max(latent,0.)
    return output
