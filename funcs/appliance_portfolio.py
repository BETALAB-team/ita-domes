"""Shared performance year, with source-specific units and fixed survey activity."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from functools import lru_cache

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'output/arera_multiyear_20261123/appliance_source_parameters.json'
OUTPUT=ROOT/'output/appliance_portfolio_20261123'
YEARS=tuple(range(2010,2026));OPTIONS=[*YEARS,'native']
FUELS=['Electric','NaturalGas','LPG','Biomass','Gasoline','DH']

@lru_cache(maxsize=1)
def parameters():return json.loads(SOURCE.read_text())

def intensity(name,year):
    row=parameters()[name]
    return float(np.interp(year,row['years'],row['values']))

def ratio(name,year,reference):
    a,b=intensity(name,year),intensity(name,reference)
    return b/a if parameters()[name]['inverse'] else a/b

def components_2013(raw,params):
    from classes.Appliances import loadLights,loadLittleAppliances,loadRefrigerators_CE,loadRefrigerators_moirae,loadScreens,loadCookings,loadStandby,loadAppliances_CE
    lights,_=loadLights(raw.copy(),params['db_lights'])
    little,_=loadLittleAppliances(raw.copy(),params['db_little_appliances'])
    fridge,_=loadRefrigerators_CE(raw.copy(),params['db_refrigerators'])
    moirae=loadRefrigerators_moirae(raw.copy(),params['db_refrigerators'])
    screens,_=loadScreens(raw.copy(),params['db_TVs'])
    cooking,_=loadCookings(raw.copy(),params['db_cookings'])
    large,_=loadAppliances_CE(raw.copy(),params['db_appliances'])
    c=pd.DataFrame(index=raw.index)
    c['lighting']=lights.lights_demand
    c['fridge']=fridge.AC*(330/365)
    c['freezer']=(fridge.refrigerators_demand-c.fridge).clip(lower=0)
    c['fridge']=fridge.refrigerators_demand-c.freezer
    c['fridge_gain']=moirae.refrigerators_demand
    c['freezer_gain']=0.  # The retained 2013 gain channel uses fridge MOIRAE only.
    tvpower=(screens.Num_TV_CRT*screens.P_CRT+screens.Num_TV_PLS*screens.P_PLS+screens.Num_TV_LCD*screens.P_LCD+screens.Num_TV_LED*screens.P_LED+screens.Num_TV_gn*screens.P_av).div(screens.n_TVs.replace(0,np.nan)).fillna(0)
    active=(330*screens.TVhours*tvpower).fillna(0)
    c['tv_standby']=(screens.TVs_demand-active).clip(lower=0)
    c['tv_active']=screens.TVs_demand-c.tv_standby
    c['tv_hours']=screens.TVhours.where(screens.n_TVs.gt(0),0)
    c['pc_desktop']=screens.Num_PC_desk*screens.EE_desk
    c['pc_notebook']=screens.Num_PC_lapt*screens.EE_lapt
    c['microwave']=raw.q_8_38H.eq(1)*float(params['db_little_appliances'].iloc[11,0])
    c['vacuum']=raw.q_8_28A.eq(1)*float(params['db_little_appliances'].iloc[0,0])
    c['standby']=raw.q_1_1_sq1*float(params['db_standby'].iloc[0,0])
    c['small_total']=little.little_appliances_demand
    c['fridge_count']=raw.q_8_2.map({0:0,1:1.,2:1.3}).fillna(1.5)
    c['microwave_count']=raw.q_8_38H.eq(1).astype(float)
    c['weight']=raw.coef_red
    # Native cooking uses the same modeled fuel inputs; retain a decomposition
    # so performance can vary without changing the household's fuel or frequency.
    cook={}
    for name,frame in [('hob',cooking.hobs_e),('oven',cooking.ovens_e)]:
        for f in ['Electric','NaturalGas','LPG','Biomass']:
            cook[name+'_'+f]=frame[f] if f in frame else pd.Series(0.,index=raw.index)
    return c.fillna(0),pd.DataFrame(cook,index=raw.index),large

def components_2021(raw,params,reference):
    from funcs.appliance_profiles_2021 import estimate_appliances_2021,FRIDGE_CAPACITY
    from funcs.stock_2021 import cooking_energy
    b=estimate_appliances_2021(raw,params);c=pd.DataFrame(index=raw.index)
    for name,col in [('lighting','lighting_kwh'),('standby','standby_kwh')]:c[name]=b[col]
    no_freezer=raw.copy();no_freezer['v7_8']=2
    c['fridge']=estimate_appliances_2021(no_freezer,params).refrigeration_kwh
    c['freezer']=(b.refrigeration_kwh-c.fridge).clip(lower=0)
    c['fridge']=b.refrigeration_kwh-c.freezer
    c['fridge_gain']=c.fridge;c['freezer_gain']=c.freezer
    table=params['db_TVs'];order={1:2,2:3,3:1,4:0};power=raw.v7_34.map({**{k:float(table.iloc[i,0]) for k,i in order.items()},5:float(table.iloc[:4,0].mean())}).fillna(0)
    hours=raw.v7_35.map({1:1.5,2:3.,3:5.,4:8.,5:12.}).fillna(0).where(raw.v7_32.eq(1),0)
    c['tv_hours']=hours;c['tv_standby']=(b.tv_kwh-330*hours*power).clip(lower=0);c['tv_active']=b.tv_kwh-c.tv_standby
    desk,port=float(table.iloc[5,0]),float(table.iloc[6,0]);count=raw.v7_37.where(raw.v7_36.eq(1),0).fillna(0)
    c['pc_desktop']=count*desk*raw.v7_38.map({1:1.,2:0.,3:.5}).fillna(0)
    c['pc_notebook']=b.computers_kwh-c.pc_desktop
    c['small_total']=b.small_appliances_kwh
    for name in ['microwave','vacuum','microwave_count']:
        c[name]=np.average(reference[name],weights=reference.weight)
    c['fridge_count']=raw.v7_5.eq(1).astype(float);c['weight']=raw.PESO
    # Split existing cooking totals by suppressing the opposite service.
    hob_raw=raw.copy();hob_raw['v7_30']=np.nan
    oven_raw=raw.copy();oven_raw['v7_26']=np.nan
    cook={}
    for name,frame in [('hob',cooking_energy(hob_raw,params['db_cookings'])),('oven',cooking_energy(oven_raw,params['db_cookings']))]:
        for f in ['Electric','NaturalGas','LPG','Biomass']:cook[name+'_'+f]=frame[f]
    return c.fillna(0),pd.DataFrame(cook,index=raw.index),b

def prepare():
    from funcs.io_functions import read_istat_data,read_appliances_data
    from funcs.annual_appliance_stock import a2013,a2021,appliance_rates,delta
    from classes.Appliances import annual_cycles_2013
    OUTPUT.mkdir(exist_ok=True);meta=OUTPUT/'input_manifest.json'
    if meta.exists():return json.loads(meta.read_text())
    raw13=read_istat_data(2013)['istat'].sort_index();p13=read_appliances_data(2013)
    c13,cook13,large13=components_2013(raw13,p13)
    rse=parameters()['rse']
    # One 2013-based normalization is transferred to both stocks, preserving
    # inter-wave differences in capacity/age/type. No balance target is fitted.
    fridge_reference=(c13.fridge*c13.weight).sum()/(c13.fridge_count*c13.weight).sum()*ratio('refrigeration',2020,2013)
    tv_reference=(c13.tv_active*c13.weight).sum()/(330*(c13.tv_hours*c13.weight).sum())*ratio('tv_active',2020,2013)
    anchors={'fridge':rse['fridge_kwh_per_device_year']/fridge_reference,'tv_active':rse['tv_effective_kw']/tv_reference}
    audits=[]
    for wave in (2013,2021):
        raw=raw13 if wave==2013 else read_istat_data(2021)['istat'].sort_index()
        params=p13 if wave==2013 else read_appliances_data(2021)
        c,cook,large=(c13,cook13,large13) if wave==2013 else components_2021(raw,params,c13)
        inp=(a2013 if wave==2013 else a2021)(raw,params);rates=appliance_rates()
        n=len(raw);general=np.zeros((n,17));gain=np.zeros_like(general);cooking=np.zeros((n,17,6));dryer=np.zeros_like(general);legacy_dryer=np.zeros_like(general)
        for j,y in enumerate(YEARS):
            multipliers={name:ratio(name,y,wave)*(anchors.get(name,1.)) for name in ['refrigeration','lighting','tv_active','tv_standby','pc_desktop','pc_notebook','standby','vacuum']}
            multipliers['fridge']=ratio('refrigeration',y,wave)*anchors['fridge']
            for name,key in [('fridge','fridge'),('freezer','refrigeration'),('lighting','lighting'),('tv_active','tv_active'),('tv_standby','tv_standby'),('pc_desktop','pc_desktop'),('pc_notebook','pc_notebook'),('standby','standby'),('vacuum','vacuum')]:
                change=c[name].to_numpy()*(multipliers[key]-1);general[:,j]+=change
                fraction=0. if name=='standby' or wave==2013 and name=='lighting' else 1.
                old_gain=c[name+'_gain'].to_numpy() if name in ['fridge','freezer'] else c[name].to_numpy()
                gain[:,j]+=fraction*old_gain*(multipliers[key]-1)
            microwave_new=c.microwave_count.to_numpy()*rse['microwave_kwh_per_device_year']
            general[:,j]+=microwave_new-c.microwave.to_numpy();gain[:,j]+=microwave_new-c.microwave.to_numpy()
            rate=intensity('dryer',y)/107
            cycles=annual_cycles_2013(raw.q_8_22) if wave==2013 else large.drying_kwh
            dryer[:,j]=cycles.to_numpy()*(rate-1)
            if wave==2013:legacy_dryer[:,j]=(47*raw.q_8_22.fillna(0)).to_numpy()*(rate-1)
            else:legacy_dryer[:,j]=dryer[:,j]
            for f in ['Electric','NaturalGas','LPG']:
                hob,oven=cook['hob_'+f],cook['oven_'+f]
                if f=='Electric':
                    hob_new=hob*ratio('hob_electric',y,wave)
                    freq=raw.q_8_34 if wave==2013 else raw.v7_30
                    fuel=raw.q_8_33 if wave==2013 else raw.v7_29
                    # Preserve each stock's existing frequency-to-hours mapping.
                    # The published 2013 loader retains class 2 as 2 h/week.
                    hours=freq.map({1:9.,2:2. if wave==2013 else 5.,3:2.5,4:1.,5:.5}).fillna(0)*47
                    oven_new=(hours*rse['oven_effective_kw']*ratio('oven_electric',y,2020)).where(fuel.eq(2)&oven.gt(0),0)
                else:
                    hob_new=hob*ratio('hob_gas',y,wave);oven_new=oven*ratio('oven_gas',y,wave)
                cooking[:,j,FUELS.index(f)]=(hob_new+oven_new-hob-oven).to_numpy()
        if wave==2013:
            corrected=np.column_stack([delta(inp,rates.loc[y]).sum(axis=1).to_numpy() for y in YEARS]+[np.zeros(n)])
            old_dish=47*raw.q_8_26.fillna(0);old_dish_energy=inp.old_dishwasher+1.5*(old_dish-inp.dishwasher_cycles)
            original=np.column_stack([(inp.washer_cycles*rates.at[y,'washer']-inp.old_washer+old_dish*rates.at[y,'dishwasher']-old_dish_energy).to_numpy() for y in YEARS]+[np.zeros(n)])
            app=np.stack([general+legacy_dryer+original,general+dryer+corrected])
            gains=np.stack([gain+.1*(legacy_dryer+original),gain+.1*(dryer+corrected)])
        else:
            changes=np.column_stack([delta(inp,rates.loc[y]).sum(axis=1).to_numpy() for y in YEARS]+[np.zeros(n)])
            app=(general+dryer+changes)[None,...];gains=(gain+.1*(dryer+changes))[None,...]
        # Native index has zero additional changes for every new family.
        assert np.all(app[:,:,16]==0) and np.all(gains[:,:,16]==0) and np.all(cooking[:,16]==0)
        assert np.isfinite(app).all() and np.isfinite(gains).all() and np.isfinite(cooking).all()
        np.savez_compressed(OUTPUT/f'inputs_{wave}.npz',ids=raw.index.to_numpy(),app_delta=app,gain_delta=gains,cooking_delta=cooking)
        c.to_csv(OUTPUT/f'components_{wave}.csv',index_label='id');cook.to_csv(OUTPUT/f'cooking_components_{wave}.csv',index_label='id')
        audits.append({'wave':wave,'households':n,'weighted_appliance_change_ktoe_2021':[float(np.dot(a[:,11],c.weight)/(11.63e6)) for a in app]})
    result={'version':'portfolio-stock-performance-v1','years':YEARS,'options':OPTIONS,'rse_normalization':anchors,'rse_observations':rse,'audit':audits,
            'unchanged_families':'No verified annual performance row for remaining small appliances; retain native coefficients. Microwave uses one RSE reference in every dated setting.',
            'gains_convention':'Retain native component-to-zone fractions: 2013 lighting and both stocks generic standby have no gain channel; other appliances follow their existing heat-gain fractions.'}
    meta.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);return result

if __name__=='__main__':prepare()
