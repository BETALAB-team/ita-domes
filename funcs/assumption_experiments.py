"""Independent weather/appliance controls for the verified hourly stock replays.

All counterfactual carrier values use the existing hourly thermal solvers.
Monthly ledgers conserve each household's annual carrier balance.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.household_weather_rerun import ROOT, OUTPUT, UNIT, FUELS, CSV_OPTIONS, save_json

EXPERIMENTS=ROOT/'output/assumption_explorer_20261119'
MONTH_STARTS=np.r_[0,np.cumsum([31,28,31,30,31,30,31,31,30,31,30])*24].astype(int)
MODELS=('2013 original','2013 corrected','2021')


def normalize(config):
    result={key:config[key] for key in ('model','arm','scenario','weather_mode','washer_mode','dishwasher_mode')}
    if result['model'] not in MODELS or result['arm'] not in ('full','reduced') or result['scenario'] not in ('provincial','era5_30'):
        raise ValueError('Unknown model, approach or weather setup')
    for name in ('weather','washer','dishwasher'):
        allowed=('dynamic','fixed') if name=='weather' else ('dynamic','fixed','native')
        if result[name+'_mode'] not in allowed:
            raise ValueError('Unknown assumption mode')
        year=int(config.get(name+'_year',2021))
        if not 2010<=year<=2025:
            raise ValueError('Assumption years must be 2010–2025')
        result[name+'_year']=year if result[name+'_mode']=='fixed' else None
    return result


def coordinates(config,year):
    return {**{k:config[k] for k in ('model','arm','scenario')},
        **{name:('native' if config[name+'_mode']=='native' else
                 year if config[name+'_mode']=='dynamic' else config[name+'_year'])
           for name in ('weather','washer','dishwasher')}}


def cache_key(config,year):
    return hashlib.sha256(json.dumps(coordinates(config,year),sort_keys=True).encode()).hexdigest()[:24]


class Experiment:
    def __init__(self,job):
        from funcs.annual_appliance_stock import a2013,a2021,appliance_rates,delta
        from funcs.io_functions import read_istat_data,read_appliances_data
        from classes.EndUse import appliance_profile_weights
        self.model=job['config']['model'];self.arm=job['config']['arm'];self.scenario=job['config']['scenario']
        self.config=job['config'];self.years=tuple(job['years']);self.folder=Path(job['folder'])/'provinces'
        self.folder.mkdir(parents=True,exist_ok=True)
        wave=2021 if self.model=='2021' else 2013
        raw=read_istat_data(wave)['istat'].sort_index()
        params=read_appliances_data(wave)
        self.inputs=(a2021 if wave==2021 else a2013)(raw,params)
        self.rates=appliance_rates();self.profile=appliance_profile_weights()
        self.monthly={};self.counts={}
        if wave==2013:
            self.group=pd.read_csv(OUTPUT/'archetypes_and_appliances_2013.csv',index_col='id')
            self.delta_reference=delta(self.inputs,self.rates.loc[2013]).sum(axis=1)
            if self.model=='2013 original':
                # Preserve the original occasional-use interpretation when RSE
                # overrides are applied to that explicitly selected method.
                corrected_cycles=self.inputs.dishwasher_cycles.copy()
                legacy_cycles=(47*raw.q_8_26).fillna(0)
                self.inputs['old_dishwasher']+=1.5*(legacy_cycles-corrected_cycles)
                self.inputs['dishwasher_cycles']=legacy_cycles
                from funcs.biomass_audit_2013 import ORIGINAL
                self.original_app=pd.read_csv(ORIGINAL/'native_households_2013.csv',index_col='id',usecols=['id','appliances_el_kWh']).appliances_el_kWh
            self.changes={year:self.changes_for(year).sum(axis=1) for year in self.years}
            self.mean_changes={year:change.groupby(self.group.E_group).mean() for year,change in self.changes.items()}
            self.mean_reference=self.delta_reference.groupby(self.group.E_group).mean()
            if self.model=='2013 original':
                self.mean_original=self.original_app.groupby(self.group.E_group).mean()
        else:
            self.raw=raw
            self.reference_changes=delta(self.inputs,self.rates.loc[2021]).sum(axis=1)

    def weather_year(self,year):
        return year if self.config['weather_mode']=='dynamic' else self.config['weather_year']

    def weather_needed(self,scenario,fallback):
        return scenario==self.scenario or (self.scenario=='era5_30' and not fallback and scenario=='provincial')

    def changes_for(self,year):
        changes={}
        for name in ('washer','dishwasher'):
            mode=self.config[name+'_mode']
            if mode=='native':
                changes[name]=pd.Series(0.,index=self.inputs.index)
            else:
                reference=year if mode=='dynamic' else self.config[name+'_year']
                changes[name]=self.inputs[name+'_cycles']*self.rates.at[reference,name]-self.inputs['old_'+name]
        return pd.DataFrame(changes)

    def appliances_2013(self,key,year,group,usage,appliances):
        change=self.changes[year]
        if self.model=='2013 corrected':
            full=group.full_app_2013-self.delta_reference.at[key]+change.at[key]
            big=group.big_2013-self.delta_reference.at[key]+change.at[key]
            gain=usage['appliances']+self.profile*1000*.1*(big-appliances['Big Appliances Demand MOIRAE (kWh/y)'])
            he=group.he_app_2013+self.mean_changes[year].at[group.E_group]-self.mean_reference.at[group.E_group]
        else:
            full=self.original_app.at[key]+change.at[key]
            gain=usage['appliances']+self.profile*1000*.1*change.at[key]
            he=group.original_E_kwh*(1+self.mean_changes[year].at[group.E_group]/self.mean_original.at[group.E_group])
        if full<0 or he<0:
            raise ValueError(f'Negative appliance demand for {key}')
        return full,gain,he

    def appliances_2021(self,identity):
        identity=identity.copy()
        reference=identity[['full_app_2021','he_app_2021','full_gain_2021','he_gain_2021']].copy()
        weight=self.raw.PESO;region=self.raw.reg
        denominator=(reference.full_app_2021*weight).groupby(region).sum()
        for year in self.years:
            difference=self.changes_for(year).sum(axis=1)-self.reference_changes
            regional=(difference*weight).groupby(region).sum()/denominator
            he_difference=reference.he_app_2021*region.map(regional)
            for arm,diff in (('full',difference),('he',he_difference)):
                identity[f'{arm}_app_{year}']=reference[f'{arm}_app_2021']+diff
                identity[f'{arm}_gain_{year}']=reference[f'{arm}_gain_2021']+.1*diff
        return identity

    def add(self,year,key,ledger,expected,weight):
        actual=ledger.sum(axis=0)
        np.testing.assert_allclose(actual,[expected[f] for f in FUELS],atol=1e-5,rtol=1e-9,
            err_msg=f'Monthly/annual carrier balance differs for {key}, {year}')
        if not np.isfinite(ledger).all() or ledger.min() < -1e-7:
            raise ValueError(f'Invalid hourly carrier consumption for {key}')
        self.monthly.setdefault(year,np.zeros((12,len(FUELS))))
        self.monthly[year]+=np.add.reduceat(ledger,MONTH_STARTS,axis=0)*weight/UNIT
        self.counts[year]=self.counts.get(year,0)+1

    def record_2013(self,year,key,expected,app,usage,water_wh,water_load,before,conversions,wood,pellet,primary,biomass,weight):
        result=np.zeros((8760,len(FUELS)))
        index={f:i for i,f in enumerate(FUELS)}
        result[:,index['Electric']]=(app+before.cooking_el_kWh+before.ahu_el_kWh)*self.profile
        cooling=np.asarray(usage['schedule_set_cooling'])<30
        cooling_weights=cooling/cooling.sum() if cooling.any() else self.profile
        result[:,index['Electric']]+=before.cooling_el_kWh*cooling_weights
        for fuel,column in (('NaturalGas','cooking_gas_kWh'),('LPG','cooking_gpl_kWh'),('Biomass','cooking_biomass_kWh')):
            result[:,index[fuel]]+=before[column]*self.profile
        water_profile=water_load*water_wh/water_load.sum() if water_load.sum()>0 else np.zeros(8760)
        for (fuel,factor),load in ((conversions[0],primary),(conversions[1],water_profile)):
            if fuel in index:
                result[:,index[fuel]]+=load*factor
        if biomass is not None:
            for name,heat in (('wood',wood),('pellet',pellet)):
                result[:,index['Biomass']]+=heat*biomass[name+'_input_factor']
        self.add(year,key,result,expected,weight)

    def record_2021(self,year,key,expected,app,cooling,heat_main,heat_aux,system,cooking,weight):
        index={f:i for i,f in enumerate(FUELS)}
        result=np.column_stack([self.profile*cooking.get(f,0.) for f in FUELS])
        result[:,index['DH']]+=self.profile*cooking.get('UnknownCentral',0.)
        result[:,index['Electric']]+=app*self.profile+cooling
        dhw=system.dhw_useful_kwh*(1-system.dhw_solar_share)
        for service,demand in (('heat',heat_main),('heat_aux',heat_aux),
            ('dhw',np.full(8760,dhw*(1-system.dhw_aux_share)/8760)),
            ('dhw_aux',np.full(8760,dhw*system.dhw_aux_share/8760))):
            fuel=system[service+'_fuel']
            if fuel=='UnknownCentral':fuel='DH'
            if fuel in index:
                result[:,index[fuel]]+=demand/system[service+'_performance']
        self.add(year,key,result,expected,weight)

    def save_monthly(self,province,count):
        assert all(self.counts[year]==count for year in self.years)
        save_json({'records':count,'years':{str(year):values.tolist() for year,values in self.monthly.items()}},
            self.folder/f'{province}_monthly.json')
        self.monthly={};self.counts={}


def collect(job):
    config=job['config'];folder=Path(job['folder'])/'provinces'
    wave=2021 if config['model']=='2021' else 2013
    setup=json.loads((OUTPUT/f'prepared_{wave}.json').read_text())
    expected=setup['records'];provinces=job.get('provinces',setup['provinces'])
    sums={year:np.zeros((12,len(FUELS))) for year in job['years']};count=0
    for province in provinces:
        marker=json.loads((folder/f'{province}.json').read_text())
        data=json.loads((folder/f'{province}_monthly.json').read_text())
        assert marker['records']==data['records']
        count+=data['records']
        for year in sums:
            sums[year]+=np.asarray(data['years'][str(year)])
    if len(provinces)==110:assert count==expected
    results={}
    for year,monthly in sums.items():
        results[cache_key(config,year)]={'coordinates':coordinates(config,year),'households':count,
            'complete_stock':len(provinces)==110,'annual':dict(zip(FUELS,monthly.sum(axis=0).tolist())),
            'monthly':{fuel:monthly[:,i].tolist() for i,fuel in enumerate(FUELS)},
            'method':'Coupled hourly simulation; 2013 empirical cooling allocated to its declared cooling schedule'}
    save_json(results,Path(job['folder'])/'results.json')
    return results


def worker(job_path,number,workers,limit=0):
    job=json.loads(Path(job_path).read_text());experiment=Experiment(job)
    wave=2021 if experiment.model=='2021' else 2013
    codes=job.get('provinces') or json.loads((OUTPUT/f'prepared_{wave}.json').read_text())['provinces']
    if wave==2021:
        from funcs.household_weather_2021 import work
    else:
        from funcs.household_weather_rerun import work_2013 as work
    for code in codes[number::workers]:
        work(code,limit,experiment=experiment)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('worker','collect'))
    parser.add_argument('job');parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1);parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    if args.action=='worker':worker(args.job,args.worker,args.workers,args.limit)
    else:collect(json.loads(Path(args.job).read_text()))
