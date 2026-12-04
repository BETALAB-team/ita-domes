"""Full independent 16-weather x 17-washer x 17-dishwasher national cube.

Sixteen dated RSE inputs plus the native appliance method are evaluated for
each appliance. Province checkpoints also retain completed household prefixes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from funcs.assumption_experiments import EXPERIMENTS,OUTPUT,ROOT,UNIT,FUELS
from funcs.household_weather_rerun import YEARS,save_json
from funcs.hourly_grid_kernels import sweep,MONTH_STARTS
from funcs.native_hourly_replay import weather_prepared

GRID=EXPERIMENTS/'full_grid'
VERSION='independent-native-1c-affine-v1'
YEAR_OPTIONS=[*YEARS,'native']
CASES=[{'model':model,'arm':arm,'scenario':scenario} for model in ('2013 original','2013 corrected','2021')
       for arm in ('full','reduced') for scenario in ('provincial','era5_30')]


def atomic_npz(path,**arrays):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temp.replace(path)


class GridExperiment:
    def __init__(self,wave,probe_limit=0):
        from classes.EndUse import appliance_profile_weights
        from funcs.annual_appliance_stock import a2013,a2021,appliance_rates,delta
        from funcs.io_functions import read_istat_data,read_appliances_data
        self.wave=wave;self.probe_limit=probe_limit;self.model='2021' if wave==2021 else '2013 corrected'
        self.years=YEARS
        self.folder=GRID/('probe_'+str(wave) if probe_limit else str(wave));self.folder.mkdir(parents=True,exist_ok=True)
        self.raw=read_istat_data(wave)['istat'].sort_index()
        params=read_appliances_data(wave)
        self.inputs=(a2021 if wave==2021 else a2013)(self.raw,params)
        self.rates=appliance_rates();self.profile=appliance_profile_weights()
        self.month_profile=np.add.reduceat(self.profile,MONTH_STARTS)
        self.month_hours=np.diff(np.r_[MONTH_STARTS,8760])
        self.deltas={name:np.column_stack([self.inputs[name+'_cycles']*self.rates.at[year,name]-self.inputs['old_'+name]
                                         for year in YEARS]+[np.zeros(len(self.inputs))]) for name in ('washer','dishwasher')}
        self.position={int(key):i for i,key in enumerate(self.raw.index)}
        self.identity=pd.read_csv(OUTPUT/f'archetypes_and_appliances_{wave}.csv',index_col='id',keep_default_na=False)
        if wave==2013:
            from classes.Appliances import annual_cycles_2013
            from funcs.biomass_audit_2013 import ORIGINAL
            self.original_app=pd.read_csv(ORIGINAL/'native_households_2013.csv',index_col='id',usecols=['id','appliances_el_kWh']).appliances_el_kWh
            self.sentinel=((47*self.raw.q_8_22-annual_cycles_2013(self.raw.q_8_22))+
                           1.5*(47*self.raw.q_8_26-annual_cycles_2013(self.raw.q_8_26)))
            legacy=(47*self.raw.q_8_26).fillna(0)
            legacy_old=self.inputs.old_dishwasher+1.5*(legacy-self.inputs.dishwasher_cycles)
            self.legacy_dish=np.column_stack([legacy*self.rates.at[y,'dishwasher']-legacy_old for y in YEARS]+[np.zeros(len(legacy))])
            eg=self.identity.E_group
            self.group_delta={name:pd.DataFrame(value,index=self.raw.index).groupby(eg).mean()
                              for name,value in self.deltas.items()}
            self.group_legacy=pd.DataFrame(self.legacy_dish,index=self.raw.index).groupby(eg).mean()
            self.group_original=self.original_app.groupby(eg).mean()
            reference=delta(self.inputs,self.rates.loc[2013]).sum(axis=1).groupby(eg).mean()
            self.reference_delta=delta(self.inputs,self.rates.loc[2013]).sum(axis=1)
            self.group_corrected=self.identity.he_app_2013.groupby(eg).first()-reference
            assignments=pd.read_csv(ROOT/'output/biomass_correction_2013_20261118/original_household_assignments.csv',
                                    usecols=['id','province'],keep_default_na=False)
            self.provinces=assignments.set_index('id').province
        else:
            self.provinces=self.identity.province
            weight=self.raw.PESO;region=self.raw.reg
            reference=delta(self.inputs,self.rates.loc[2021]).sum(axis=1)
            self.native_app=self.identity.full_app_2021-reference
            self.native_gain=self.identity.full_gain_2021-.1*reference
            total=(self.identity.full_app_2021*weight).groupby(region).sum()
            self.he_deltas={}
            for name,values in self.deltas.items():
                adjusted=values-(self.inputs[name+'_cycles']*self.rates.at[2021,name]-self.inputs['old_'+name]).to_numpy()[:,None]
                regional=pd.DataFrame(adjusted,index=self.raw.index).mul(weight,axis=0).groupby(region).sum().div(total,axis=0)
                self.he_deltas[name]=regional.loc[region].set_axis(self.raw.index).to_numpy()*self.identity.he_app_2021.to_numpy()[:,None]
        self.counts=self.provinces.value_counts().to_dict()
        assert len(self.counts)==110 and sum(self.counts.values())==(20000 if wave==2013 else 54069)
        del self.raw,self.inputs,self.identity,self.rates,self.provinces

    def appliances_2021(self,identity):return identity

    def begin(self,province):
        self.province=province;self.path=self.folder/f'{province}.npz'
        self.started=time.perf_counter();self.last_save=self.started;self.new_records=0
        self.done=set();self.solver_years=0;self.maximum_error=0.
        shape=(2 if self.wave==2013 else 1,2,2,16,17,17,12,6)
        checkpoint=self.folder/f'{province}_partial.npz'
        if checkpoint.exists():
            with np.load(checkpoint) as source:
                assert str(source['version'])==VERSION
                self.cube=source['monthly'].copy();self.done=set(source['ids'].astype(int).tolist())
                self.solver_years=int(source['solver_years']);self.maximum_error=float(source['maximum_error'])
        else:self.cube=np.zeros(shape)
        frame=pd.read_csv(OUTPUT/str(self.wave)/f'{province}.csv',keep_default_na=False,
                          usecols=['id','model','scenario','approach','weather_year',*FUELS])
        frame['model']=frame.model.astype(str)
        # Keep only the unambiguous provincial controls. The original 30-file
        # proxy uses the identical province whenever it belongs to that set.
        self.control=frame.loc[frame.scenario.eq('provincial')].set_index(['id','model','approach','weather_year'])
        self.proxy_control=frame.loc[frame.scenario.eq('era5_30')].set_index(['id','model','approach','weather_year'])

    def skip_house(self,key):return int(key) in self.done

    def checkpoint(self,complete=False):
        path=self.path if complete else self.folder/f'{self.province}_partial.npz'
        atomic_npz(path,monthly=self.cube,ids=np.array(sorted(self.done),dtype=np.int64),version=np.array(VERSION),
                   solver_years=np.array(self.solver_years),maximum_error=np.array(self.maximum_error))
        save_json({'wave':self.wave,'province':self.province,'households':len(self.done),'total_households':int(self.counts[self.province]),
                   'complete':complete and not self.probe_limit,'solver_years':self.solver_years,'maximum_control_error_kwh':self.maximum_error,
                   'elapsed_seconds':time.perf_counter()-self.started,'version':VERSION},
                  self.folder/f'{self.province}{"" if complete else "_progress"}.json')
        self.last_save=time.perf_counter()

    def finish_house(self,key):
        self.done.add(int(key));self.new_records+=1
        if time.perf_counter()-self.last_save>=60:self.checkpoint()
        if self.new_records%5==0:print('GRID',self.wave,self.province,len(self.done),self.counts[self.province],
            'seconds',round(time.perf_counter()-self.started,1),'solver_years',self.solver_years,flush=True)

    def finish_province(self,province):
        target=min(self.probe_limit,int(self.counts[province])) if self.probe_limit else int(self.counts[province])
        assert len(self.done)==target,(province,len(self.done),target)
        assert np.isfinite(self.cube).all() and self.cube.min()>=-1e-7
        self.checkpoint(complete=True)
        print('GRID COMPLETED',self.wave,province,len(self.done),time.perf_counter()-self.started,flush=True)

    def validate(self,key,model,arm,year,monthly,option,proxy=False):
        expected=(self.proxy_control if proxy else self.control).loc[(key,model,arm,year),list(FUELS)].to_numpy(dtype=float)
        actual=monthly[option,option].sum(axis=0)
        error=np.abs(actual-expected)
        self.maximum_error=max(self.maximum_error,float(error.max()))
        if not np.all(error<=1e-5+1e-8*np.abs(expected)):
            raise ValueError(f'Grid/native control differs for {key} {model} {arm} {year}: {actual} vs {expected}')

    def add(self,model_index,arm_index,weather_index,monthly,weight,fallback):
        scaled=monthly*(weight/UNIT)
        if weather_index==16:
            self.cube[model_index,arm_index,1]+=scaled[None,...]
        else:
            self.cube[model_index,arm_index,0,weather_index]+=scaled
            if not fallback:self.cube[model_index,arm_index,1,weather_index]+=scaled

    def call(self,prepared,usage,temperature,cooling,gains,weights,weather,volume,native):
        from eureca_building.config import CONFIG
        assert CONFIG.ts_per_hour==1 and CONFIG.start_time_step==0 and CONFIG.final_time_step==8760
        people=usage['people']*(usage['n_px']*(110*.55))
        result=sweep(prepared,people,self.profile,np.asarray(temperature),np.asarray(cooling),gains,weights,
            weather.hourly_data['out_air_specific_humidity'],weather.hourly_data['out_air_pressure'],volume,
            0,8760,100,CONFIG.time_step,native)
        self.solver_years+=len(gains)
        return result

    def sweep_2013(self,key,zone,baseline,weathers,cti,fallback,usage,he_usage,group,before,appliances,water_load,dhw_degree,target_temperature,conversions,biomass):
        i=self.position[int(key)];eg=group.E_group
        washer=self.deltas['washer'][i,:,None]
        corrected=washer+self.deltas['dishwasher'][i,None,:]
        original=washer+self.legacy_dish[i,None,:]
        original_app=self.original_app.at[key]+original
        corrected_app=self.original_app.at[key]-self.sentinel.at[key]+corrected
        gain=usage['appliances'].sum()
        np.testing.assert_allclose(usage['appliances'],self.profile*gain,rtol=1e-11,atol=1e-8)
        original_gain=gain+1000*.1*original
        corrected_big_shift=(group.big_2013-self.reference_delta.at[key]
                             -appliances['Big Appliances Demand MOIRAE (kWh/y)'])
        corrected_gain=gain+1000*.1*(corrected_big_shift+corrected)
        group_w=self.group_delta['washer'].loc[eg].to_numpy()[:,None]
        original_he=group.original_E_kwh*(1+(group_w+self.group_legacy.loc[eg].to_numpy()[None,:])/self.group_original.at[eg])
        corrected_he=self.group_corrected.at[eg]+group_w+self.group_delta['dishwasher'].loc[eg].to_numpy()[None,:]
        apps=((original_app,original_he),(corrected_app,corrected_he))
        gains=((original_gain,original_gain*original_he/original_app),(corrected_gain,corrected_gain*corrected_he/corrected_app))
        weight=float(before.coeff)
        base=np.zeros((12,6));base[:,0]=(before.cooking_el_kWh+before.ahu_el_kWh)*self.month_profile
        cooling=np.asarray(usage['schedule_set_cooling'])<30
        cool_weights=cooling/cooling.sum() if cooling.any() else self.profile
        base[:,0]+=before.cooling_el_kWh*np.add.reduceat(cool_weights,MONTH_STARTS)
        for col,field in ((1,'cooking_gas_kWh'),(2,'cooking_gpl_kWh'),(3,'cooking_biomass_kWh')):base[:,col]=before[field]*self.month_profile
        water_total=water_load.sum()
        water_month=np.add.reduceat(water_load,MONTH_STARTS)/water_total if water_total>0 else np.zeros(12)
        weights=np.zeros((8760,3));weights[:,0]=1.
        if biomass is not None:
            weights[:,1]=biomass['wood_fraction'];weights[:,2]=biomass['pellet_fraction']
        weather_options=[(j,weathers[year]) for j,year in enumerate(YEARS)]+([(16,cti)] if fallback else [])
        for w,weather in weather_options:
            prepared=weather_prepared(baseline,zone,weather)
            water_wh=dhw_degree*(target_temperature-weather.general_data['average_out_air_db_temperature'])
            for arm in range(2):
                joined=np.concatenate([gains[m][arm].ravel() for m in range(2)])
                unique,inverse=np.unique(joined,return_inverse=True)
                stats=self.call(prepared,usage,(usage if arm==0 else he_usage)['schedule_set_heating'],usage['schedule_set_cooling'],
                                unique,weights,weather,zone._volume,True)
                for model in range(2):
                    values=stats[inverse[model*289:(model+1)*289]].reshape(17,17,12,4)
                    monthly=np.broadcast_to(base,(17,17,12,6)).copy()
                    monthly[:,:,:,0]+=apps[model][arm][:,:,None]*self.month_profile
                    main=values[:,:,:,0]+values[:,:,:,3]
                    if model==1:
                        main=main-values[:,:,:,1]-values[:,:,:,2]
                        if biomass is not None:
                            monthly[:,:,:,3]+=values[:,:,:,1]*biomass['wood_input_factor']+values[:,:,:,2]*biomass['pellet_input_factor']
                    (fuel,factor),(water_fuel,water_factor)=conversions[model==0]
                    if fuel in FUELS:monthly[:,:,:,FUELS.index(fuel)]+=main*factor
                    if water_fuel in FUELS:monthly[:,:,:,FUELS.index(water_fuel)]+=water_wh*water_month*water_factor
                    if w<16:self.validate(key,('2013 original','2013 corrected')[model],('full','reduced')[arm],YEARS[w],monthly,16 if model==0 else w)
                    else:
                        for index,year in enumerate(YEARS):self.validate(key,('2013 original','2013 corrected')[model],('full','reduced')[arm],year,monthly,16 if model==0 else index,True)
                    self.add(model,arm,w,monthly,weight,fallback)
        self.finish_house(key)

    def sweep_2021(self,key,zone,baseline,weathers,cti,fallback,usage,group,row,system,cooking,main,auxiliary,reduced_main,he_temperature,split):
        i=self.position[int(key)]
        full_delta=self.deltas['washer'][i,:,None]+self.deltas['dishwasher'][i,None,:]
        he_delta=self.he_deltas['washer'][i,:,None]+self.he_deltas['dishwasher'][i,None,:]
        apps=(self.native_app.at[key]+full_delta,group.he_app_2021+he_delta)
        gains=((self.native_gain.at[key]+.1*full_delta)*1000,(group.he_gain_2021+.1*he_delta)*1000)
        base=np.column_stack([self.month_profile*cooking.get(f,0.) for f in FUELS])
        base[:,5]+=self.month_profile*cooking.get('UnknownCentral',0.)
        water=system.dhw_useful_kwh*(1-system.dhw_solar_share)
        for name,share in (('dhw',1-system.dhw_aux_share),('dhw_aux',system.dhw_aux_share)):
            fuel=system[name+'_fuel'];fuel='DH' if fuel=='UnknownCentral' else fuel
            if fuel in FUELS:base[:,FUELS.index(fuel)]+=water*share/system[name+'_performance']*self.month_hours/8760
        heat_fuels=[]
        for name in ('heat','heat_aux'):
            fuel=system[name+'_fuel'];heat_fuels.append('DH' if fuel=='UnknownCentral' else fuel)
        weather_options=[(j,weathers[year]) for j,year in enumerate(YEARS)]+([(16,cti)] if fallback else [])
        for w,weather in weather_options:
            prepared=weather_prepared(baseline,zone,weather)
            for arm in range(2):
                unique,inverse=np.unique(gains[arm],return_inverse=True)
                stats=np.zeros((len(unique),12,4))
                heat_main=main if arm==0 else reduced_main
                auxiliary_fraction=np.where((system.heat_aux_fuel!='None')&auxiliary,np.where(heat_main,.5,1.),0.)
                for share,main_cool,aux_cool,active in split:
                    target=np.minimum(np.where(main_cool,25. if row.v5_0==1 else 26.,40.),np.where(aux_cool,25. if row.v5_8_new==1 else 26.,40.))
                    weights=np.empty((8760,3))
                    weights[:,0]=share*(row.v3_0>0)*(1-auxiliary_fraction)*(1-system.heat_solar_share)/1000
                    weights[:,1]=share*(row.v3_0>0)*auxiliary_fraction/1000
                    weights[:,2]=share*active/np.where(aux_cool&~main_cool&(row.v5_8_new in (3,5)),2.2,system.cool_eer)/1000
                    stats+=self.call(prepared,usage,usage['schedule_set_heating'] if arm==0 else he_temperature,target,unique,weights,weather,zone._volume,False)
                values=stats[inverse].reshape(17,17,12,4)
                monthly=np.broadcast_to(base,(17,17,12,6)).copy()
                monthly[:,:,:,0]+=apps[arm][:,:,None]*self.month_profile+values[:,:,:,2]
                for j,name in enumerate(('heat','heat_aux')):
                    if heat_fuels[j] in FUELS:monthly[:,:,:,FUELS.index(heat_fuels[j])]+=values[:,:,:,j]/system[name+'_performance']
                if w<16:self.validate(key,'2021',('full','reduced')[arm],YEARS[w],monthly,w)
                else:
                    for index,year in enumerate(YEARS):self.validate(key,'2021',('full','reduced')[arm],year,monthly,index,True)
                self.add(0,arm,w,monthly,float(row.PESO),fallback)
        self.finish_house(key)


def work(wave,number,workers,provinces=None,limit=0):
    import msvcrt
    experiment=GridExperiment(wave,limit)
    codes=provinces or sorted(experiment.counts,key=lambda code:(-int(experiment.counts[code]),code))
    locks=experiment.folder/'_locks';locks.mkdir(exist_ok=True)
    from funcs.household_weather_rerun import work_2013
    from funcs.household_weather_2021 import work as work_2021
    for province in codes:
        if (experiment.folder/f'{province}.json').exists() and not limit:continue
        with (locks/f'{province}.lock').open('a+b') as stream:
            if stream.seek(0,2)==0:stream.write(b'0');stream.flush()
            stream.seek(0)
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:continue
            try:
                if (experiment.folder/f'{province}.json').exists() and not limit:continue
                experiment.begin(province)
                (work_2013 if wave==2013 else work_2021)(province,limit,experiment=experiment)
            finally:
                stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def status():
    result={'version':VERSION,'national_combinations':55488,'waves':{}}
    for wave,total in ((2013,20000),(2021,54069)):
        folder=GRID/str(wave);completed={p.stem:json.loads(p.read_text()) for p in folder.glob('??.json')}
        partial=[json.loads(p.read_text()) for p in folder.glob('??_progress.json') if p.stem[:2] not in completed]
        result['waves'][str(wave)]={'complete_provinces':len(completed),'households':sum(x['households'] for x in [*completed.values(),*partial]),
            'total_households':total,'solver_years':sum(x['solver_years'] for x in [*completed.values(),*partial])}
    return result


def collect():
    progress=status()
    assert all(progress['waves'][str(w)]['complete_provinces']==110 and progress['waves'][str(w)]['households']==n
               for w,n in ((2013,20000),(2021,54069))),progress
    cube=np.zeros((12,16,17,17,12,6));maximum=0.
    for wave,offset in ((2013,0),(2021,8)):
        for path in sorted((GRID/str(wave)).glob('??.npz')):
            with np.load(path) as source:
                assert str(source['version'])==VERSION
                value=source['monthly'];maximum=max(maximum,float(source['maximum_error']))
                cube[offset:offset+value.shape[0]*4]+=value.reshape(value.shape[0]*4,16,17,17,12,6)
    assert np.isfinite(cube).all() and cube.min()>=-1e-7
    atomic_npz(GRID/'national_cube.npz',monthly=cube)
    np.save(GRID/'national_monthly.npy',cube)
    manifest={'complete':False,'simulation_complete':True,'version':VERSION,'shape':list(cube.shape),'cases':CASES,'weather_years':list(YEARS),
              'washer_years':YEAR_OPTIONS,'dishwasher_years':YEAR_OPTIONS,'carriers':list(FUELS),'dtype':'float64','unit':'ktoe',
              'national_combinations':55488,'households':{'2013':20000,'2021':54069},'maximum_household_control_error_kwh':maximum}
    save_json(manifest,GRID/'manifest.json')
    print(json.dumps(manifest),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('work','status','collect'))
    parser.add_argument('--wave',type=int,choices=(2013,2021));parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1);parser.add_argument('--provinces',nargs='+');parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    if args.action=='work':work(args.wave,args.worker,args.workers,args.provinces,args.limit)
    elif args.action=='collect':collect()
    else:print(json.dumps(status()),flush=True)
