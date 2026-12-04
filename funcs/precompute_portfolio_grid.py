"""Coupled 16-weather x 17-shared-appliance-year experiments, all 12 cases."""
import argparse,json,os,time,gc,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from funcs.precompute_assumption_grid import GridExperiment,atomic_npz,CASES
from funcs.household_weather_rerun import ROOT,OUTPUT,YEARS,FUELS,save_json,UNIT
from funcs.hourly_grid_kernels import MONTH_STARTS
from funcs.native_hourly_replay import weather_prepared
from funcs.appliance_portfolio import OUTPUT as INPUTS,OPTIONS,prepare

GRID=ROOT/'output/assumption_explorer_20261119/portfolio_grid'
VERSION='shared-appliance-portfolio-1c-v2'

class PortfolioExperiment(GridExperiment):
    def __init__(self,wave,probe_limit=0):
        from funcs.io_functions import read_istat_data,read_appliances_data
        from funcs.annual_appliance_stock import a2013,a2021,appliance_rates,delta
        from classes.Appliances import annual_cycles_2013
        from classes.EndUse import appliance_profile_weights
        prepare();self.wave=wave;self.probe_limit=probe_limit;self.model='2021' if wave==2021 else '2013 corrected';self.years=YEARS
        self.folder=GRID/('probe_'+str(wave) if probe_limit else str(wave));self.folder.mkdir(parents=True,exist_ok=True)
        raw=read_istat_data(wave)['istat'].sort_index();params=read_appliances_data(wave)
        self.profile=appliance_profile_weights();self.month_profile=np.add.reduceat(self.profile,MONTH_STARTS)
        self.month_hours=np.diff(np.r_[MONTH_STARTS,8760]);self.position={int(k):i for i,k in enumerate(raw.index)}
        with np.load(INPUTS/f'inputs_{wave}.npz') as f:
            np.testing.assert_array_equal(raw.index,f['ids']);self.app_delta=f['app_delta'];self.gain_delta=f['gain_delta'];self.cooking_delta=f['cooking_delta']
        identity=pd.read_csv(OUTPUT/f'archetypes_and_appliances_{wave}.csv',index_col='id',keep_default_na=False)
        inp=(a2013 if wave==2013 else a2021)(raw,params);rates=appliance_rates()
        reference=delta(inp,rates.loc[wave]).sum(axis=1)
        if wave==2013:
            before=pd.read_csv(ROOT/'output/clima_native_replication_20261111/native_households_2013.csv',index_col='id',usecols=['id','appliances_el_kWh'])
            self.original_app=before.appliances_el_kWh
            self.sentinel=(47*raw.q_8_22-annual_cycles_2013(raw.q_8_22))+1.5*(47*raw.q_8_26-annual_cycles_2013(raw.q_8_26))
            self.corrected_app=self.original_app-self.sentinel
            eg=identity.E_group
            self.group_original=self.original_app.groupby(eg).mean();self.group_corrected=self.corrected_app.groupby(eg).mean()
            self.group_app_delta=[pd.DataFrame(x,index=raw.index).groupby(eg).mean() for x in self.app_delta]
            self.reference_delta=reference
            a=pd.read_csv(ROOT/'output/biomass_correction_2013_20261118/original_household_assignments.csv',usecols=['id','province'],keep_default_na=False)
            self.provinces=a.set_index('id').province
        else:
            self.provinces=identity.province;weight=raw.PESO;region=raw.reg
            self.native_app=identity.full_app_2021-reference
            self.native_gain=identity.full_gain_2021-.1*reference
            denominator=(identity.full_app_2021*weight).groupby(region).sum()
            self.he_app_delta=pd.DataFrame(self.app_delta[0]-reference.to_numpy()[:,None],index=raw.index).mul(weight,axis=0).groupby(region).sum().div(denominator,axis=0).loc[region].set_axis(raw.index).to_numpy()*identity.he_app_2021.to_numpy()[:,None]
            self.he_gain_delta=pd.DataFrame(self.gain_delta[0]-.1*reference.to_numpy()[:,None],index=raw.index).mul(weight,axis=0).groupby(region).sum().div(denominator,axis=0).loc[region].set_axis(raw.index).to_numpy()*identity.he_app_2021.to_numpy()[:,None]
        self.counts=self.provinces.value_counts().to_dict();assert len(self.counts)==110

    def begin(self,province):
        self.province=province;self.path=self.folder/f'{province}.npz';self.started=time.perf_counter();self.last_save=self.started;self.new_records=0
        self.done=set();self.solver_years=0;self.maximum_error=0.
        shape=(2 if self.wave==2013 else 1,2,2,16,17,12,6)
        checkpoint=self.folder/f'{province}_partial.npz'
        if checkpoint.exists():
            with np.load(checkpoint) as f:
                assert str(f['version'])==VERSION;self.cube=f['monthly'].copy();self.done=set(f['ids'].astype(int));self.solver_years=int(f['solver_years'])
        else:self.cube=np.zeros(shape)

    def checkpoint(self,complete=False):
        path=self.path if complete else self.folder/f'{self.province}_partial.npz'
        atomic_npz(path,monthly=self.cube,ids=np.array(sorted(self.done),dtype=np.int64),version=np.array(VERSION),solver_years=np.array(self.solver_years))
        save_json({'wave':self.wave,'province':self.province,'households':len(self.done),'total_households':int(self.counts[self.province]),'complete':complete and not self.probe_limit,'solver_years':self.solver_years,'elapsed_seconds':time.perf_counter()-self.started,'version':VERSION},self.folder/f'{self.province}{"" if complete else "_progress"}.json')
        self.last_save=time.perf_counter()

    def sweep_2013(self,key,zone,baseline,weathers,cti,fallback,usage,he_usage,group,before,appliances,water_load,dhw_degree,target_temperature,conversions,biomass):
        i=self.position[int(key)];eg=group.E_group;extra=self.cooking_delta[i]
        original_app=self.original_app.at[key]+self.app_delta[0,i]
        corrected_app=self.corrected_app.at[key]+self.app_delta[1,i]
        gain=usage['appliances'].sum()
        shift=group.big_2013-self.reference_delta.at[key]-appliances['Big Appliances Demand MOIRAE (kWh/y)']
        full_gains=(gain+1000*(self.gain_delta[0,i]+.5*extra[:,0]),gain+1000*(.1*shift+self.gain_delta[1,i]+.5*extra[:,0]))
        original_he=group.original_E_kwh*(1+self.group_app_delta[0].loc[eg].to_numpy()/self.group_original.at[eg])
        corrected_he=self.group_corrected.at[eg]+self.group_app_delta[1].loc[eg].to_numpy()
        apps=((original_app,original_he),(corrected_app,corrected_he))
        gains=((full_gains[0],full_gains[0]*original_he/original_app),(full_gains[1],full_gains[1]*corrected_he/corrected_app))
        assert all(np.min(a)>-1e-7 for row in apps for a in row)
        base=np.zeros((12,6));base[:,0]=(before.cooking_el_kWh+before.ahu_el_kWh)*self.month_profile
        cooling=np.asarray(usage['schedule_set_cooling'])<30;cw=cooling/cooling.sum() if cooling.any() else self.profile
        base[:,0]+=before.cooling_el_kWh*np.add.reduceat(cw,MONTH_STARTS)
        for col,field in ((1,'cooking_gas_kWh'),(2,'cooking_gpl_kWh'),(3,'cooking_biomass_kWh')):base[:,col]=before[field]*self.month_profile
        wt=water_load.sum();wm=np.add.reduceat(water_load,MONTH_STARTS)/wt if wt>0 else np.zeros(12)
        weights=np.zeros((8760,3));weights[:,0]=1.
        if biomass is not None:weights[:,1]=biomass['wood_fraction'];weights[:,2]=biomass['pellet_fraction']
        options=[(j,weathers[y]) for j,y in enumerate(YEARS)]+([(16,cti)] if fallback else [])
        for w,weather in options:
            prepared=weather_prepared(baseline,zone,weather);water_wh=dhw_degree*(target_temperature-weather.general_data['average_out_air_db_temperature'])
            for arm in range(2):
                joined=np.concatenate([gains[m][arm] for m in range(2)]);unique,inverse=np.unique(joined,return_inverse=True)
                stats=self.call(prepared,usage,(usage if arm==0 else he_usage)['schedule_set_heating'],usage['schedule_set_cooling'],unique,weights,weather,zone._volume,True)
                for model in range(2):
                    values=stats[inverse[model*17:(model+1)*17]]
                    monthly=np.broadcast_to(base,(17,12,6)).copy()+extra[:,None,:]*self.month_profile[None,:,None]
                    monthly[:,:,0]+=apps[model][arm][:,None]*self.month_profile
                    main=values[:,:,0]+values[:,:,3]
                    if model==1:
                        main=main-values[:,:,1]-values[:,:,2]
                        if biomass is not None:monthly[:,:,3]+=values[:,:,1]*biomass['wood_input_factor']+values[:,:,2]*biomass['pellet_input_factor']
                    (fuel,factor),(water_fuel,water_factor)=conversions[model==0]
                    if fuel in FUELS:monthly[:,:,FUELS.index(fuel)]+=main*factor
                    if water_fuel in FUELS:monthly[:,:,FUELS.index(water_fuel)]+=water_wh*wm*water_factor
                    self.add(model,arm,w,monthly,float(before.coeff),fallback)
        self.finish_house(key)

    def sweep_2021(self,key,zone,baseline,weathers,cti,fallback,usage,group,row,system,cooking,main,auxiliary,reduced_main,he_temperature,split):
        i=self.position[int(key)];extra=self.cooking_delta[i]
        apps=(self.native_app.at[key]+self.app_delta[0,i],group.he_app_2021+self.he_app_delta[i])
        gains=((self.native_gain.at[key]+self.gain_delta[0,i]+.5*extra[:,0])*1000,(group.he_gain_2021+self.he_gain_delta[i]+.5*extra[:,0])*1000)
        assert min(a.min() for a in apps)>-1e-7
        base=np.column_stack([self.month_profile*cooking.get(f,0.) for f in FUELS]);base[:,5]+=self.month_profile*cooking.get('UnknownCentral',0.)
        water=system.dhw_useful_kwh*(1-system.dhw_solar_share)
        for name,share in (('dhw',1-system.dhw_aux_share),('dhw_aux',system.dhw_aux_share)):
            fuel=system[name+'_fuel'];fuel='DH' if fuel=='UnknownCentral' else fuel
            if fuel in FUELS:base[:,FUELS.index(fuel)]+=water*share/system[name+'_performance']*self.month_hours/8760
        heat_fuels=['DH' if system[n+'_fuel']=='UnknownCentral' else system[n+'_fuel'] for n in ('heat','heat_aux')]
        options=[(j,weathers[y]) for j,y in enumerate(YEARS)]+([(16,cti)] if fallback else [])
        for w,weather in options:
            prepared=weather_prepared(baseline,zone,weather)
            for arm in range(2):
                unique,inverse=np.unique(gains[arm],return_inverse=True);stats=np.zeros((len(unique),12,4));heat_main=main if arm==0 else reduced_main
                af=np.where((system.heat_aux_fuel!='None')&auxiliary,np.where(heat_main,.5,1.),0.)
                for share,mc,ac,active in split:
                    target=np.minimum(np.where(mc,25. if row.v5_0==1 else 26.,40.),np.where(ac,25. if row.v5_8_new==1 else 26.,40.))
                    weights=np.empty((8760,3));weights[:,0]=share*(row.v3_0>0)*(1-af)*(1-system.heat_solar_share)/1000;weights[:,1]=share*(row.v3_0>0)*af/1000
                    weights[:,2]=share*active/np.where(ac&~mc&(row.v5_8_new in (3,5)),2.2,system.cool_eer)/1000
                    stats+=self.call(prepared,usage,usage['schedule_set_heating'] if arm==0 else he_temperature,target,unique,weights,weather,zone._volume,False)
                values=stats[inverse];monthly=np.broadcast_to(base,(17,12,6)).copy()+extra[:,None,:]*self.month_profile[None,:,None]
                monthly[:,:,0]+=apps[arm][:,None]*self.month_profile+values[:,:,2]
                for j,name in enumerate(('heat','heat_aux')):
                    if heat_fuels[j] in FUELS:monthly[:,:,FUELS.index(heat_fuels[j])]+=values[:,:,j]/system[name+'_performance']
                self.add(0,arm,w,monthly,float(row.PESO),fallback)
        self.finish_house(key)

def epw_weather(province):
    from eureca_building.weather import WeatherFile
    return {year:WeatherFile(str(ROOT/f'output/weather/era5_provinces_adjusted/{year}/{province}_{year}_ERA5.epw'),year=2023,time_steps=1,azimuth_subdivisions=8,height_subdivisions=4) for year in YEARS}

def work(wave,number=0,workers=1,provinces=None,limit=0):
    import msvcrt
    from funcs import household_weather_rerun as h13,household_weather_2021 as h21
    h13.annual_weather=epw_weather;h21.annual_weather=epw_weather
    e=PortfolioExperiment(wave,limit);codes=provinces or sorted(e.counts,key=lambda c:(-int(e.counts[c]),c));locks=e.folder/'_locks';locks.mkdir(exist_ok=True)
    for province in codes:
        if (e.folder/f'{province}.json').exists() and not limit:continue
        with (locks/f'{province}.lock').open('a+b') as stream:
            if stream.seek(0,2)==0:stream.write(b'0');stream.flush()
            stream.seek(0)
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:continue
            try:
                if (e.folder/f'{province}.json').exists() and not limit:continue
                e.begin(province);(h13.work_2013 if wave==2013 else h21.work)(province,limit,experiment=e)
            finally:stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)

def collect():
    cube=np.zeros((12,16,17,12,6));coverage={}
    for wave,offset,total in [(2013,0,20000),(2021,8,54069)]:
        count=0;files=list((GRID/str(wave)).glob('??.npz'));assert len(files)==110
        for path in sorted(files):
            with np.load(path) as f:
                assert str(f['version'])==VERSION;count+=len(f['ids']);v=f['monthly'];cube[offset:offset+v.shape[0]*4]+=v.reshape(v.shape[0]*4,16,17,12,6)
        assert count==total;coverage[str(wave)]=count
    assert np.isfinite(cube).all() and cube.min()>-1e-7
    old=np.load(ROOT/'output/assumption_explorer_20261119/full_grid/national_monthly.npy',mmap_mode='r')
    error=float(np.max(np.abs(cube[:,:,16]-old[:,:,16,16])))
    np.testing.assert_allclose(cube[:,:,16],old[:,:,16,16],rtol=1e-8,atol=1e-5)
    np.save(GRID/'national_monthly.npy',cube);atomic_npz(GRID/'national_cube.npz',monthly=cube)
    save_json({'complete':True,'version':VERSION,'shape':list(cube.shape),'cases':CASES,'weather_years':list(YEARS),'appliance_years':OPTIONS,'carriers':list(FUELS),'unit':'ktoe','national_combinations':3264,'households':coverage,'maximum_native_control_error_ktoe':error},GRID/'manifest.json')
    print(json.dumps({'complete':True,'combinations':3264,'maximum_native_control_error_ktoe':error}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['work','collect']);p.add_argument('--wave',type=int,choices=[2013,2021]);p.add_argument('--provinces',nargs='+');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    work(a.wave,provinces=a.provinces,limit=a.limit) if a.action=='work' else collect()
