"""Exact-hourly fixed-temperature campaigns for the complete ISTAT stocks.

Phases share the immutable geometry and compact weather, then batch thermostat
policies inside each thermal solve. Calibration uses Full provincial results;
the selected policies transfer unchanged to Full/H/E and both weather setups.
"""
import argparse,collections,gc,hashlib,json,logging,os,pickle,time
from pathlib import Path
import numpy as np
import pandas as pd
from funcs.precompute_portfolio_grid import PortfolioExperiment
from funcs.precompute_assumption_grid import atomic_npz
from funcs.household_weather_rerun import ROOT,OUTPUT,FUELS,UNIT,save_json
from funcs.household_behaviour_inputs import BLOCKS
from funcs.hourly_grid_kernels import MONTH_STARTS
from funcs.native_hourly_replay import weather_prepared
from funcs.system_efficiency_inputs import conversion_ratio
from funcs.setpoint_grid_kernels import sweep_setpoints

DEST=ROOT/'output/setpoint_calibration_20261125'
STAGE=ROOT/'tmp/setpoint_calibration_20261125'
VERSION='setpoint-campaign-v1'
ACTIVITY=ROOT/'output/household_stock_behaviour_20261125'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def state_specs(wave,config):
    records={}
    def add(w,a,s,b=0):
        key=f'w{w}_a{a}_s{s}_b{b}'
        records.setdefault(key,{'key':key,'weather':w,'appliance':a,'system':s,'behaviour':b})
        return key
    series={str(y):add(y,y,y) for y in config['years']}
    if config.get('decomposition',False):
        for w in [2013,2021]:
            for a in [2013,2021]:add(w,a,2013)
        if wave==2013:add(2013,2013,2021)
        add(2013,2013,2013,1)
    states=list(records.values());lookup={r['key']:i for i,r in enumerate(states)}
    hh=[i for i,r in enumerate(states) if r['key'] in [series.get('2013'),series.get('2021')] or (config.get('decomposition',False) and r['weather'] in (2013,2021) and (r['appliance']!=r['weather'] or r['system']==2013 or r['behaviour']==1 or wave==2013 and r['system']==2021))]
    return states,{int(y):lookup[k] for y,k in series.items()},hh

def prepare_shared_inputs():
    """Cache the legacy 2013 cooling calculation once, with exact source hashes."""
    from funcs.io_functions import read_istat_data,read_appliances_data
    from classes.Appliances import loadCooling
    folder=DEST/'shared_inputs';folder.mkdir(parents=True,exist_ok=True)
    before_path=ROOT/'output/clima_native_replication_20261111/native_households_2013.csv'
    key={'cross_activity':sha(ACTIVITY/'cross_activity_2013.csv'),'appliance_code':sha(ROOT/'classes/Appliances.py'),
         'native_cooling_source':sha(before_path),'appliance_parameters':sha(ROOT/'resources/appliances_data/Database_elettrodomestici_2013.xlsx')}
    meta=folder/'legacy_cooling_2013.json';path=folder/'legacy_cooling_2013.npz'
    if meta.exists() and path.exists() and json.loads(meta.read_text())['sources']==key:return
    raw=read_istat_data(2013)['istat'].sort_index();p=read_appliances_data(2013)
    cross=pd.read_csv(ACTIVITY/'cross_activity_2013.csv',index_col='id').loc[raw.index]
    old_hours=raw[['q_5_8A','q_5_8B','q_5_8C']].to_numpy();new_hours=cross[['cool_am','cool_pm','cool_night']].to_numpy()
    mask=np.any(old_hours!=new_hours,axis=1)
    modified=raw.loc[mask].copy();modified[['q_5_8A','q_5_8B','q_5_8C']]=new_hours[mask]
    changed=pd.read_csv(before_path,index_col='id',usecols=['id','cooling_el_kWh']).cooling_el_kWh.reindex(raw.index).copy()
    changed.loc[modified.index]=loadCooling(modified,p['db_cool'],p['db_cool_cor']).EE_demand_cool
    atomic_npz(path,ids=raw.index.to_numpy(),changed=changed.to_numpy())
    save_json({'sources':key,'rows':len(raw),'recomputed_changed_rows':int(mask.sum()),'method':'Exact row-independent CoolingSystems loader on changed operating-hour rows; unchanged rows retain their identical native calculation.'},meta)

def prepare_sample(size=2000,seed=20261125):
    """Systematic PPS draws within region/main-heating-fuel strata.

    Draw multiplicities receive stratum_weight / number_of_draws. The original
    full-stock weights are untouched; these design weights are pilot-only.
    """
    from funcs.io_functions import read_istat_data
    DEST.mkdir(parents=True,exist_ok=True)
    reports={}
    for wave in [2013,2021]:
        raw=read_istat_data(wave)['istat'].sort_index();d=pd.DataFrame(index=raw.index)
        d['region']=raw.reg;d['weight']=raw.coef_red if wave==2013 else raw.PESO
        source=ROOT/('output/biomass_correction_2013_20261118/original_household_assignments.csv' if wave==2013 else 'output/hourly_weather_rerun_20261118/systems_2021.csv')
        f=pd.read_csv(source,index_col='id',keep_default_na=False)
        d['fuel']=f['heating_fuel' if wave==2013 else 'heat_fuel'].replace({'UnknownCentral':'DH'})
        groups=list(d.groupby(['region','fuel'],sort=True))
        if size<len(groups):raise ValueError('Pilot draws must cover every nonempty region/fuel stratum')
        base=min(6,max(1,size//len(groups)))
        weights=np.array([g.weight.sum() for _,g in groups]);allocation=np.full(len(groups),base,dtype=int)
        remaining=max(0,size-int(allocation.sum()));extra=remaining*weights/weights.sum()
        allocation+=np.floor(extra).astype(int)
        for j in np.argsort(-(extra-np.floor(extra)))[:size-int(allocation.sum())]:allocation[j]+=1
        rng=np.random.default_rng(seed+wave);records=[]
        for ((region,fuel),g),n in zip(groups,allocation):
            q=(np.arange(n)+rng.random())/n;cdf=g.weight.cumsum().to_numpy()/g.weight.sum()
            indices=np.minimum(np.searchsorted(cdf,q),len(g)-1)
            for i,multiplicity in collections.Counter(indices).items():
                records.append({'id':int(g.index[i]),'region':int(region),'fuel':fuel,'pilot_weight':float(multiplicity*g.weight.sum()/n),'original_weight':float(g.weight.iloc[i]),'draws':int(multiplicity)})
        frame=pd.DataFrame(records).sort_values('id');assert frame.id.is_unique
        np.testing.assert_allclose(frame.pilot_weight.sum(),d.weight.sum(),rtol=1e-12)
        frame.to_csv(DEST/f'pilot_weights_{wave}.csv',index=False)
        reports[str(wave)]={'unique_households':len(frame),'draws':int(frame.draws.sum()),'expanded_households':float(frame.pilot_weight.sum()),'strata':len(groups)}
    save_json({'method':'Systematic probability-proportional-to-weight draws in region/main heating fuel strata; multiplicity expansion weights. Pilot calibration only.','seed':seed,'requested_draws':size,'waves':reports},DEST/'pilot_sample.json')

class SetpointExperiment(PortfolioExperiment):
    def __init__(self,wave,config_path,limit=0):
        super().__init__(wave,limit)
        from funcs.io_functions import read_istat_data
        self.config_path=Path(config_path);self.config=json.loads(self.config_path.read_text());self.wave=wave;self.limit=limit
        self.phase=self.config['name'];self.folder=DEST/self.phase/str(wave);self.folder.mkdir(parents=True,exist_ok=True)
        policy=self.config.get('policies_by_wave',{}).get(str(wave),self.config.get('policies'))
        self.policies=np.array(policy,dtype=float);assert self.policies.ndim==2 and self.policies.shape[1]==2
        self.policy_names=[f'H{h:+.5f}_C{c:+.5f}' for h,c in self.policies]
        self.states,self.series,self.hh_state_indices=state_specs(wave,self.config)
        self.arms=self.config.get('arms',['full','reduced']);self.scenarios=self.config.get('scenarios',['provincial','era5_30'])
        self.years=tuple(sorted({r['weather'] for r in self.states}));self.services=None
        self.cross=pd.read_csv(ACTIVITY/f'cross_activity_{wave}.csv',index_col='id',keep_default_na=False)
        self.native_activity=pd.read_csv(ACTIVITY/f'native_activity_{wave}.csv',index_col='id',keep_default_na=False)
        self.selected=None;self.pilot_weights=None
        if self.config.get('pilot',False):
            samples=pd.read_csv(DEST/f'pilot_weights_{wave}.csv',index_col='id');self.selected=set(samples.index);self.pilot_weights=samples.pilot_weight
        if wave==2013:
            self.survey=read_istat_data(2013)['istat']
            with np.load(DEST/'shared_inputs/legacy_cooling_2013.npz') as f:self.changed_cooling=pd.Series(f['changed'],index=f['ids'])
        self.fingerprint=hashlib.sha256((json.dumps(self.config,sort_keys=True)+sha(ROOT/'funcs/setpoint_campaign.py')+sha(ROOT/'funcs/setpoint_grid_kernels.py')).encode()).hexdigest()

    def begin(self,province):
        self.province=province;self.started=time.time();self.last_save=self.started;self.done=set();self.solver_years=0
        ids=self.provinces.index[self.provinces.eq(province)]
        if self.selected is not None:ids=ids[ids.isin(self.selected)]
        if self.limit:ids=ids[:self.limit]
        self.ids=np.sort(ids.to_numpy(dtype=int));self.local_position={int(k):i for i,k in enumerate(self.ids)}
        p,a,s,q=len(self.policies),len(self.arms),len(self.scenarios),len(self.states)
        self.cube=np.zeros((p,a,s,q,12,6));self.hh=np.full((len(self.ids),p,a,s,len(self.hh_state_indices),6),np.nan)
        self.weight=np.zeros(len(self.ids));self.solver_counts=0;self.reused=False
        self.reused_slots=set()
        reuse=self.config.get('reuse')
        if reuse:
            path=DEST/reuse/str(self.wave)/f'{province}.npz'
            if path.exists():
                with np.load(path) as old:
                    if np.array_equal(old['ids'],self.ids):
                        old_policy=[tuple(x) for x in old['policies']];old_states=json.loads(str(old['states']))
                        old_keys={x['key']:i for i,x in enumerate(old_states)}
                        old_hh_indices=old['hh_state_indices'].tolist();old_hh_keys={old_states[k]['key']:j for j,k in enumerate(old_hh_indices)}
                        old_arms=json.loads(str(old['arms']));old_scens=json.loads(str(old['scenarios']))
                        for pi,pol in enumerate(self.policies):
                            if tuple(pol) not in old_policy:continue
                            op=old_policy.index(tuple(pol))
                            for ai,arm in enumerate(self.arms):
                                for si,scene in enumerate(self.scenarios):
                                    if arm not in old_arms or scene not in old_scens:continue
                                    oa=old_arms.index(arm);os_=old_scens.index(scene)
                                    for qi,state in enumerate(self.states):
                                        if state['key'] not in old_keys:continue
                                        self.cube[pi,ai,si,qi]=old['monthly'][op,oa,os_,old_keys[state['key']]]
                                        if qi in self.hh_state_indices:
                                            if state['key'] not in old_hh_keys:continue
                                            hi=self.hh_state_indices.index(qi);self.hh[:,pi,ai,si,hi]=old['household_annual'][:,op,oa,os_,old_hh_keys[state['key']]]
                                        self.reused_slots.add((pi,ai,si,qi))
                        self.reused=bool(self.reused_slots)
        partial=self.folder/f'{province}_partial.pickle'
        if partial.exists():
            with partial.open('rb') as f:d=pickle.load(f)
            assert d['fingerprint']==self.fingerprint
            for k in ['done','cube','hh','weight','solver_years','solver_counts']:setattr(self,k,d[k])

    def skip_house(self,key):return int(key) not in self.local_position or int(key) in self.done

    def checkpoint(self):
        d={k:getattr(self,k) for k in ['done','cube','hh','weight','solver_years','solver_counts']};d['fingerprint']=self.fingerprint
        path=self.folder/f'{self.province}_partial.pickle';tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:pickle.dump(d,f,protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path);self.last_save=time.time()
        save_json({'complete':False,'wave':self.wave,'province':self.province,'households':len(self.done),'expected':len(self.ids),'elapsed_seconds':time.time()-self.started,'solver_years':self.solver_years},self.folder/f'{self.province}_progress.json')

    def finish_house(self,key):
        self.done.add(int(key))
        if time.time()-self.last_save>45:self.checkpoint()
        if len(self.done)%20==0:print('SETPOINT',self.phase,self.wave,self.province,len(self.done),'seconds',round(time.time()-self.started,1),flush=True)

    def emit(self,key,ai,si,qi,monthly,weight):
        assert monthly.shape==(len(self.policies),12,6) and np.isfinite(monthly).all() and monthly.min()>-1e-6,(key,qi)
        li=self.local_position[int(key)];self.weight[li]=weight
        hi=self.hh_state_indices.index(qi) if qi in self.hh_state_indices else None
        for pi in range(len(self.policies)):
            if (pi,ai,si,qi) in self.reused_slots:continue
            self.cube[pi,ai,si,qi]+=monthly[pi]*(weight/UNIT)
            if hi is not None:self.hh[li,pi,ai,si,hi]=monthly[pi].sum(axis=0)

    def call_policy(self,key,prepared,usage,heat,cool,gain,weights,weather,zone,native):
        from eureca_building.config import CONFIG
        from funcs.setpoint_probe_capture import save_fixture
        fixture=DEST/'probes'/f'fixture_{self.wave}_{self.province}.pickle'
        if self.config.get('capture_fixture',False) and not fixture.exists():
            fixture.parent.mkdir(exist_ok=True,parents=True)
            save_fixture(fixture,prepared,usage,self.profile,heat,cool,gain,weights,weather,zone._volume,native_humidity=native,metadata={'wave':self.wave,'id':int(key),'province':self.province})
        result=sweep_setpoints(prepared,usage['people']*(usage['n_px']*(110*.55)),self.profile,np.asarray(heat),np.asarray(cool),
            np.full(len(self.policies),gain),weights,weather.hourly_data['out_air_specific_humidity'],weather.hourly_data['out_air_pressure'],zone._volume,
            self.policies[:,0],self.policies[:,1],time_step=CONFIG.time_step,native_humidity=native)
        self.solver_years+=len(self.policies);self.solver_counts+=1
        return result

    def ratios_2013(self,key,row,biomass,years):
        fuel,water=self.current_conversion
        result={}
        for year in years:
            values=[conversion_ratio(row,2013,fuel[0],'heat',year=year,generation=self.services['eff_generation'])[0],
                    conversion_ratio(row,2013,water[0],'water',year=year,generation=self.services['dhw_eff_generation'])[0],
                    conversion_ratio(row,2013,'Electric','cool',year=year)[0]]
            if biomass is not None:
                values += [conversion_ratio(row,2013,'Biomass','heat',year=year,aux=True,generation=biomass[k+'_efficiency'],curve=k+'_stove')[0] for k in ['wood','pellet']]
            result[year]=values
        return result

    def sweep_2013(self,key,zone,baseline,weathers,cti,fallback,usage,he_usage,group,before,appliances,water_load,dhw_degree,target_temperature,conversions,biomass):
        from classes.EndUse import User
        from funcs.he_group_swap import fractional_heating
        from funcs.aux_functions import fascia_climatica
        row=self.survey.loc[key];b=self.cross.loc[key];i=self.position[int(key)];eg=group.E_group;user=User(str(key))
        native_heat=np.asarray(usage['schedule_set_heating']);cross_full={**usage};cross_he={**he_usage}
        offset=2. if row.q_3_0 in (1,2) and (row.q_2_32C==1 or row.q_2_32D==1) else 0.
        lo=(18. if row.q_3_13_2==1 or row.q_3_13_3==1 or row.q_3_19_6==1 else 10.)+offset;hi=21.+offset
        if (native_heat>0).any():
            cross_full['schedule_set_heating'],_=fractional_heating(user,native_heat,b[BLOCKS].to_numpy(dtype=float),key,(lo,hi))
            cross_he['schedule_set_heating'],_=fractional_heating(user,he_usage['schedule_set_heating'],b[['he_'+c for c in BLOCKS]].to_numpy(dtype=float),key,(10,21))
        native_cool=np.asarray(usage['schedule_set_cooling']);days=(native_cool.reshape(365,24)<30).any(axis=1)
        cross_cool=native_cool.reshape(365,24).copy();pattern=user.create_prof(*b[['cool_am','cool_pm','cool_night']],key)
        if days.any():cross_cool[days]=40-pattern*(40-float(native_cool.min()))
        elif pattern.any() and row.q_5_7 in (1,2,3):
            data=row.to_dict();data.update(id=int(key),Fascia_clima=fascia_climatica(int(row.reg)))
            for col,v in zip(['q_5_8A','q_5_8B','q_5_8C'],b[['cool_am','cool_pm','cool_night']]):data[col]=v
            state=np.random.get_state()
            try:np.random.seed(int(key));user.substitute_istat_coolingTSP(data);cross_cool=user.coolingTSP.reshape(365,24)
            finally:np.random.set_state(state)
        cross_cool=cross_cool.ravel();wm=np.add.reduceat(water_load,MONTH_STARTS)/water_load.sum() if water_load.sum()>0 else np.zeros(12)
        weights=np.zeros((8760,3));weights[:,0]=1.
        if biomass is not None:weights[:,1]=biomass['wood_fraction'];weights[:,2]=biomass['pellet_fraction']
        self.current_conversion=conversions[False];(fuel,factor),(waterfuel,waterfactor)=self.current_conversion
        ratios=self.ratios_2013(key,row,biomass,{s['system'] for s in self.states})
        grouped=collections.defaultdict(list)
        for qi,s in enumerate(self.states):grouped[(s['weather'],s['appliance'],s['behaviour'])].append(qi)
        weight=float(self.pilot_weights.at[key]) if self.pilot_weights is not None else float(before.coeff)
        weather_cache={}
        for (wy,ay,bmode),qis in grouped.items():
            y=ay-2010;extra=self.cooking_delta[i,y]
            fullapp=self.corrected_app.at[key]+self.app_delta[1,i,y]
            heapp=self.group_corrected.at[eg]+self.group_app_delta[1].loc[eg].iloc[y]
            shift=group.big_2013-self.reference_delta.at[key]-appliances['Big Appliances Demand MOIRAE (kWh/y)']
            gain=usage['appliances'].sum()+1000*(.1*shift+self.gain_delta[1,i,y]+.5*extra[0])
            apps=[fullapp,heapp];gains=[gain,gain*heapp/fullapp]
            if bmode:
                assert ay==2013
                apps=[fullapp+b.app_change_full,heapp+b.he_app_change_full]
                gains=[gain+1000*b.gain_change_full,gains[1]+1000*b.he_gain_change_full]
            base=np.zeros((12,6));base[:,0]=(before.cooking_el_kWh+before.ahu_el_kWh)*self.month_profile
            for j,c in [(1,'cooking_gas_kWh'),(2,'cooking_gpl_kWh'),(3,'cooking_biomass_kWh')]:base[:,j]=before[c]*self.month_profile
            base+=extra[None,:]*self.month_profile[:,None]
            if bmode:base+=np.array([b.get('cooking_delta_'+f,0.) for f in FUELS])[None,:]*self.month_profile[:,None]
            cool=cross_cool if bmode else native_cool;cw=cool<30;cm=np.add.reduceat(cw/cw.sum() if cw.any() else self.profile,MONTH_STARTS)
            cooling=float(self.changed_cooling.at[key]) if bmode else float(before.cooling_el_kWh)
            uses=[(cross_full if bmode else usage),(cross_he if bmode else he_usage)]
            for si,scene in enumerate(self.scenarios):
                weather=cti if scene=='era5_30' and fallback else weathers[wy]
                cachekey=('cti' if scene=='era5_30' and fallback else wy)
                if cachekey not in weather_cache:weather_cache[cachekey]=weather_prepared(baseline,zone,weather)
                water=dhw_degree*(target_temperature-weather.general_data['average_out_air_db_temperature'])
                for ai,arm in enumerate(self.arms):
                    armidx=0 if arm=='full' else 1
                    if all((pi,ai,si,qi) in self.reused_slots for pi in range(len(self.policies)) for qi in qis):continue
                    stats=self.call_policy(key,weather_cache[cachekey],usage,uses[armidx]['schedule_set_heating'],cool,gains[armidx],weights,weather,zone,True)
                    for qi in qis:
                        r=ratios[self.states[qi]['system']];monthly=np.broadcast_to(base,(len(self.policies),12,6)).copy()
                        monthly[:,:,0]+=apps[armidx]*self.month_profile[None,:]+cooling*cm[None,:]*r[2]
                        main=stats[:,:,0]+stats[:,:,3]-stats[:,:,1]-stats[:,:,2]
                        if fuel in FUELS:monthly[:,:,FUELS.index(fuel)]+=main*factor*r[0]
                        if waterfuel in FUELS:monthly[:,:,FUELS.index(waterfuel)]+=water*wm[None,:]*waterfactor*r[1]
                        if biomass is not None:monthly[:,:,3]+=stats[:,:,1]*biomass['wood_input_factor']*r[3]+stats[:,:,2]*biomass['pellet_input_factor']*r[4]
                        self.emit(key,ai,si,qi,monthly,weight)
        self.finish_house(key)

    def sweep_2021(self,key,zone,baseline,weathers,cti,fallback,usage,group,row,system,cooking,main,auxiliary,reduced_main,he_temperature,split):
        from classes.EndUse import User
        from funcs.stock_2021 import seasonal_operation
        from funcs.aux_functions import fascia_climatica
        from funcs.coupled_2021 import room_schedules
        from funcs.sensitivity_2021 import ROOMS
        b=self.cross.loc[key];i=self.position[int(key)];user=User(str(key));climate=fascia_climatica(row.reg)
        newmain=seasonal_operation(user,b[BLOCKS].to_numpy(dtype=float),row.v3_7,user.periodi_risc[climate],key,fractional=True)
        newhe=seasonal_operation(user,b[['he_'+c for c in BLOCKS]].to_numpy(dtype=float),row.v3_7,user.periodi_risc[climate],key,fractional=True)
        winter=np.repeat(np.r_[np.ones(user.periodi_risc[climate][0]),np.zeros(user.periodi_risc[climate][1]-user.periodi_risc[climate][0]),np.ones(365-user.periodi_risc[climate][1])],24)
        setback=18. if row.v3_9a==1 or row.v3_9b==1 else 10.
        newtemps=[np.where(on|auxiliary,21.,setback*winter*(row.v3_0>0)*(row.v3_7!=6)) for on in [newmain,newhe]]
        newcool=seasonal_operation(user,b[['cool_am','cool_pm','cool_night']].to_numpy(dtype=float),row.v5_6,user.periodi_raff[climate],key,cooling=True,fractional=True)
        auxcool=np.logical_or.reduce([s[2] for s in split]);newsplit=room_schedules((newcool,auxcool),row.v5_0,row.v5_8_new,ROOMS[row.v1_8_mfr])
        ratios={}
        for sy in {s['system'] for s in self.states}:
            r={}
            for svc in ['heat','heat_aux','dhw','dhw_aux']:
                aux=svc.endswith('aux');water=svc.startswith('dhw');kind=row[('v4_12_new' if aux else 'v4_0') if water else ('v3_10_new' if aux else 'v3_0')]
                network=.88 if kind==1 else (.94 if kind==2 else 1.)
                r[svc]=conversion_ratio(row,2021,system[svc+'_fuel'],'water' if water else 'heat',year=sy,aux=aux,generation=float(system[svc+'_performance'])/network)[0]
            r['cool']=conversion_ratio(row,2021,'Electric','cool',year=sy)[0]
            r['portable']=conversion_ratio(row,2021,'Electric','cool',year=sy,aux=True,curve='cool_portable')[0];ratios[sy]=r
        grouped=collections.defaultdict(list)
        for qi,s in enumerate(self.states):grouped[(s['weather'],s['appliance'],s['behaviour'])].append(qi)
        weight=float(self.pilot_weights.at[key]) if self.pilot_weights is not None else float(row.PESO)
        weather_cache={}
        for (wy,ay,bmode),qis in grouped.items():
            y=ay-2010;extra=self.cooking_delta[i,y]
            apps=[self.native_app.at[key]+self.app_delta[0,i,y],group.he_app_2021+self.he_app_delta[i,y]]
            gains=[(self.native_gain.at[key]+self.gain_delta[0,i,y]+.5*extra[0])*1000,(group.he_gain_2021+self.he_gain_delta[i,y]+.5*extra[0])*1000]
            if bmode:
                assert ay==2013
                apps=[apps[0]+b.app_change_full,apps[1]+group.he_app_2021*b.he_app_change_full]
                gains=[gains[0]+1000*b.gain_change_full,gains[1]+1000*group.he_app_2021*b.he_gain_change_full]
            base=np.column_stack([self.month_profile*cooking.get(f,0.) for f in FUELS]);base[:,5]+=self.month_profile*cooking.get('UnknownCentral',0.)
            base+=extra[None,:]*self.month_profile[:,None]
            if bmode:base+=np.array([b.get('cooking_delta_'+f,0.) for f in FUELS])[None,:]*self.month_profile[:,None]
            water=system.dhw_useful_kwh*(1-system.dhw_solar_share)
            for si,scene in enumerate(self.scenarios):
                weather=cti if scene=='era5_30' and fallback else weathers[wy]
                cachekey='cti' if scene=='era5_30' and fallback else wy
                if cachekey not in weather_cache:weather_cache[cachekey]=weather_prepared(baseline,zone,weather)
                for ai,arm in enumerate(self.arms):
                    armidx=0 if arm=='full' else 1
                    if all((pi,ai,si,qi) in self.reused_slots for pi in range(len(self.policies)) for qi in qis):continue
                    active_main=(newmain if armidx==0 else newhe) if bmode else (main if armidx==0 else reduced_main)
                    temp=newtemps[armidx] if bmode else (usage['schedule_set_heating'] if armidx==0 else he_temperature)
                    af=np.where((system.heat_aux_fuel!='None')&auxiliary,np.where(active_main,.5,1.),0.)
                    values=np.zeros((len(self.policies),12,5))
                    for share,mc,ac,active in (newsplit if bmode else split):
                        target=np.minimum(np.where(mc,25. if row.v5_0==1 else 26.,40.),np.where(ac,25. if row.v5_8_new==1 else 26.,40.))
                        portable=ac&~mc&(row.v5_8_new in (3,5))
                        weights=np.empty((8760,4));weights[:,0]=share*(row.v3_0>0)*(1-af)*(1-system.heat_solar_share)/1000;weights[:,1]=share*(row.v3_0>0)*af/1000
                        weights[:,2]=share*active/np.where(portable,2.2,system.cool_eer)/1000;weights[:,3]=weights[:,2]*portable
                        values+=self.call_policy(key,weather_cache[cachekey],usage,temp,target,gains[armidx],weights,weather,zone,False)
                    for qi in qis:
                        r=ratios[self.states[qi]['system']];monthly=np.broadcast_to(base,(len(self.policies),12,6)).copy()
                        monthly[:,:,0]+=apps[armidx]*self.month_profile[None,:]+(values[:,:,2]-values[:,:,4])*r['cool']+values[:,:,4]*r['portable']
                        for j,svc in enumerate(['heat','heat_aux']):
                            fuel=system[svc+'_fuel'];fuel='DH' if fuel=='UnknownCentral' else fuel
                            if fuel in FUELS:monthly[:,:,FUELS.index(fuel)]+=values[:,:,j]/system[svc+'_performance']*r[svc]
                        for svc,share in [('dhw',1-system.dhw_aux_share),('dhw_aux',system.dhw_aux_share)]:
                            fuel=system[svc+'_fuel'];fuel='DH' if fuel=='UnknownCentral' else fuel
                            if fuel in FUELS:monthly[:,:,FUELS.index(fuel)]+=water*share/system[svc+'_performance']*self.month_hours[None,:]/8760*r[svc]
                        self.emit(key,ai,si,qi,monthly,weight)
        self.finish_house(key)

    def finish_province(self,province):
        assert len(self.done)==len(self.ids),(province,len(self.done),len(self.ids))
        assert np.isfinite(self.hh).all(),(province,'household results missing')
        for hi,qi in enumerate(self.hh_state_indices):
            expected=(self.hh[:,:,:,:,hi,:]*self.weight[:,None,None,None,None]).sum(axis=0)/UNIT
            np.testing.assert_allclose(expected,self.cube[:,:,:,qi].sum(axis=-2),atol=1e-7,rtol=1e-10)
        error=0.
        if not self.config.get('pilot',False) and not self.limit:
            native=np.where(np.all(self.policies==0,axis=1))[0]
            if len(native):
                pi=int(native[0]);oldpath=ROOT/f'output/assumption_explorer_20261119/portfolio_grid/{self.wave}/{province}.npz'
                with np.load(oldpath) as old:
                    for qi,state in enumerate(self.states):
                        if state['system']!=2013 or state['behaviour']!=0:continue
                        for ai,arm in enumerate(self.arms):
                            for si,scene in enumerate(self.scenarios):
                                target=old['monthly'][1 if self.wave==2013 else 0,['full','reduced'].index(arm),['provincial','era5_30'].index(scene),state['weather']-2010,state['appliance']-2010]
                                error=max(error,float(np.max(abs(self.cube[pi,ai,si,qi]-target))))
                                np.testing.assert_allclose(self.cube[pi,ai,si,qi],target,atol=1e-6,rtol=1e-8)
                prior=ROOT/f'output/household_stock_behaviour_20261125/{self.wave}/{province}.npz'
                if prior.exists():
                    with np.load(prior) as old:
                        for qi,state in enumerate(self.states):
                            if (state['weather'],state['appliance'],state['system'])!=(2013,2013,2013):continue
                            for ai,arm in enumerate(self.arms):
                                for si,scene in enumerate(self.scenarios):
                                    target=old['monthly'][state['behaviour'],['full','reduced'].index(arm),['provincial','era5_30'].index(scene)]
                                    np.testing.assert_allclose(self.cube[pi,ai,si,qi],target,atol=1e-6,rtol=1e-8)
        self.checkpoint()
        atomic_npz(self.folder/f'{province}.npz',monthly=self.cube,household_annual=self.hh,weights=self.weight,ids=self.ids,policies=self.policies,
          hh_state_indices=np.array(self.hh_state_indices),states=np.array(json.dumps(self.states)),arms=np.array(json.dumps(self.arms)),scenarios=np.array(json.dumps(self.scenarios)),fingerprint=np.array(self.fingerprint))
        save_json({'complete':True,'wave':self.wave,'province':province,'households':len(self.done),'pilot':self.config.get('pilot',False),'solver_years':self.solver_years,'kernel_calls':self.solver_counts,'native_max_error_ktoe':error,'elapsed_seconds':time.time()-self.started,'reused_slots':len(self.reused_slots),'fingerprint':self.fingerprint},self.folder/f'{province}.json')
        (self.folder/f'{province}_partial.pickle').unlink(missing_ok=True)
        print('SETPOINT COMPLETE',self.phase,self.wave,province,len(self.done),round(time.time()-self.started,1),'native_error',error,flush=True)

def weather_helper():
    import importlib.util
    helper=STAGE/'province_weather.py'
    spec=importlib.util.spec_from_file_location('setpoint_weather_stage',helper);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def load_weather(province,wave,years,worker_dir,canonical=False):
    """Load compact weather once per province from the staged verified ZIPs."""
    from eureca_building.weather import WeatherFile
    helper=STAGE/'province_weather.py'
    if helper.exists() and not canonical:
        paths=weather_helper().ensure_province_weather(province,worker_dir)['epw_by_year']
    else:paths={y:ROOT/f'output/weather/era5_provinces_adjusted/{y}/{province}_{y}_ERA5.epw' for y in sorted(set(years)|{wave})}
    return {y:WeatherFile(str(paths.get(y,paths.get(str(y)))),year=2023,time_steps=1,azimuth_subdivisions=8,height_subdivisions=4) for y in sorted(set(years)|{wave})}

def work(wave,config_path,provinces=None,limit=0):
    import msvcrt,shutil
    from funcs import household_weather_rerun as h13,household_weather_2021 as h21
    e=SetpointExperiment(wave,config_path,limit);logging.getLogger().setLevel(logging.CRITICAL)
    original=h13.input_factor
    def capture(services,*args,**kwargs):e.services=services;return original(services,*args,**kwargs)
    h13.input_factor=capture
    locks=e.folder/'_locks';locks.mkdir(exist_ok=True)
    for province in provinces or sorted(e.counts,key=lambda p:(-int(e.counts[p]),p)):
        if (e.folder/f'{province}.json').exists() and not limit:
            assert json.loads((e.folder/f'{province}.json').read_text())['fingerprint']==e.fingerprint,'Completed result uses a different source/configuration'
            continue
        with (locks/f'{province}.lock').open('a+b') as stream:
            if stream.seek(0,2)==0:stream.write(b'0');stream.flush()
            stream.seek(0)
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:continue
            try:
                if (e.folder/f'{province}.json').exists() and not limit:
                    assert json.loads((e.folder/f'{province}.json').read_text())['fingerprint']==e.fingerprint
                    continue
                e.begin(province)
                worker_dir=STAGE/'weather_workers'/f'{os.getpid()}_{province}';worker_dir.mkdir(parents=True,exist_ok=True)
                canonical=e.config.get('weather_source')=='canonical'
                h13.annual_weather=lambda p:load_weather(p,wave,e.years,worker_dir,canonical);h21.annual_weather=h13.annual_weather
                if len(e.ids):(h13.work_2013 if wave==2013 else h21.work)(province,0,experiment=e)
                else:e.finish_province(province)
                # Only verified temporary weather extractions owned by this worker.
                receipt=worker_dir/f'{province}_weather_receipt.json'
                if receipt.exists():weather_helper().release_province_weather(province,worker_dir)
                gc.collect()
            finally:stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)

def collect(config_path):
    config=json.loads(Path(config_path).read_text());folder=DEST/config['name'];coverage={};maxerror=0.
    for wave,total in [(2013,20000),(2021,54069)]:
        files=sorted((folder/str(wave)).glob('??.npz'));assert len(files)==110
        national=None;ids=[];solver=0
        for path in files:
            with np.load(path) as f:
                if national is None:national=np.zeros_like(f['monthly']);policies=f['policies'];states=str(f['states']);arms=str(f['arms']);scenes=str(f['scenarios']);hh_indices=f['hh_state_indices']
                national+=f['monthly'];ids.extend(f['ids'].tolist())
            meta=json.loads(path.with_suffix('.json').read_text());assert meta['complete'];solver+=meta['solver_years'];maxerror=max(maxerror,meta['native_max_error_ktoe'])
        assert len(ids)==len(set(ids))
        if not config.get('pilot',False):assert len(ids)==total
        atomic_npz(folder/f'national_{wave}.npz',monthly=national,policies=policies,states=np.array(states),arms=np.array(arms),scenarios=np.array(scenes),hh_state_indices=hh_indices)
        coverage[str(wave)]={'households':len(ids),'solver_years':solver}
    save_json({'complete':True,'version':VERSION,'phase':config['name'],'config':config,'coverage':coverage,'maximum_native_control_error_ktoe':maxerror},folder/'manifest.json')
    print('SETPOINT CAMPAIGN COMPLETE',json.dumps(coverage),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','sample','work','collect']);p.add_argument('--wave',type=int,choices=[2013,2021]);p.add_argument('--config',type=Path);p.add_argument('--provinces',nargs='+');p.add_argument('--limit',type=int,default=0);p.add_argument('--sample-size',type=int,default=2000);a=p.parse_args()
    if a.action=='prepare':prepare_shared_inputs()
    elif a.action=='sample':prepare_sample(a.sample_size)
    elif a.action=='work':work(a.wave,a.config,a.provinces,a.limit)
    else:collect(a.config)
