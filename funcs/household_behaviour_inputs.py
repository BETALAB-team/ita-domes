"""Weighted conditional activity transport between the independent ISTAT waves.

Equipment presence, capacity, fuel, age, building and household expansion weights
stay attached to the receiving stock. Only the listed operating quantities move.
The same-wave state is the exact existing model. Cross-wave activities use a
weighted rank transport within region and household-size class, among owners.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'output/household_stock_behaviour_20261125'
VERSION='conditional-activity-transport-v1'
BLOCKS=['heat_am','heat_pm','heat_night']

def transport(receiving,donors,columns,owner):
    """Keep within-household block timing; match weighted ranks of total activity."""
    result=receiving[columns].copy(); donor_ids=pd.Series(-1,index=receiving.index,dtype='int64')
    fallback=pd.Series('',index=receiving.index,dtype=object)
    for (region,size),idx in receiving.loc[receiving[owner]].groupby(['region','size']).groups.items():
        candidates=donors[donors[owner] & donors.region.eq(region) & donors['size'].eq(size)]
        level='region + residents'
        if candidates.empty:
            candidates=donors[donors[owner] & donors.region.eq(region)];level='region'
        if candidates.empty:
            candidates=donors[donors[owner] & donors['size'].eq(size)];level='residents, national'
        if candidates.empty:
            candidates=donors[donors[owner]];level='national'
        if candidates.empty:raise ValueError(f'No donor owners: {owner}')
        target=receiving.loc[idx].sort_index()
        order=np.argsort(target[columns].sum(axis=1).to_numpy(),kind='stable');target=target.iloc[order]
        source=candidates.sort_index();source=source.iloc[np.argsort(source[columns].sum(axis=1).to_numpy(),kind='stable')]
        q=(target.weight.cumsum()-.5*target.weight)/target.weight.sum()
        cdf=source.weight.cumsum().to_numpy()/source.weight.sum()
        chosen=source.iloc[np.minimum(np.searchsorted(cdf,q.to_numpy()),len(source)-1)]
        result.loc[target.index]=chosen[columns].to_numpy();donor_ids.loc[target.index]=chosen.index.to_numpy()
        fallback.loc[target.index]=level
    return result,donor_ids,fallback

def features(wave,raw,identity,components,large):
    from classes.Appliances import annual_cycles_2013
    from funcs.stock_2021 import operating_hours
    f=pd.DataFrame(index=raw.index)
    f['region']=raw.reg.astype(int);f['size']=(raw.q_1_1_sq1 if wave==2013 else raw.ncomp_mfr).clip(upper=5).astype(int)
    f['weight']=raw.coef_red if wave==2013 else raw.PESO
    if wave==2013:
        f[BLOCKS]=raw[['q_3_11A','q_3_11B','q_3_11C']].clip(0,8).to_numpy()
        f[['cool_am','cool_pm','cool_night']]=raw[['q_5_8A','q_5_8B','q_5_8C']].clip(0,8).to_numpy()
        f['heat_owner']=raw.q_3_0.gt(0);f['cool_owner']=raw.q_5_0.gt(0)
        f['washer_owner']=raw.q_8_13.gt(0);f['dryer_owner']=raw.q_8_21.gt(0);f['dish_owner']=raw.q_8_26.gt(0)
        f['washer_cycles']=annual_cycles_2013(raw.q_8_14).where(f.washer_owner,0)
        f['dryer_cycles']=annual_cycles_2013(raw.q_8_22).where(f.dryer_owner,0)
        f['dish_cycles']=annual_cycles_2013(raw.q_8_26).where(f.dish_owner,0)
        h,o=raw.q_8_31,raw.q_8_34;f['hob_owner']=raw.q_8_30.gt(0);f['oven_owner']=raw.q_8_33.gt(0)
    else:
        hours=pd.read_csv(ROOT/'output/hourly_weather_rerun_20261118/operating_hours_2021.csv',index_col='id').loc[raw.index]
        f[BLOCKS]=hours[['heat0','heat1','heat2']].to_numpy()
        f[['cool_am','cool_pm','cool_night']]=hours[['cool0','cool1','cool2']].to_numpy()
        f['heat_owner']=raw.v3_0.gt(0);f['cool_owner']=raw.v5_0.gt(0)
        f['washer_owner']=raw.v7_10.eq(1);f['dryer_owner']=raw.v7_16.eq(1);f['dish_owner']=raw.v7_19.eq(1)
        f['washer_cycles']=(47*raw.v7_12a).where(raw.v7_12b.ne(1),18).where(f.washer_owner,0)
        f['dryer_cycles']=large.drying_kwh;f['dish_cycles']=large.dishwashing_kwh/1.5
        h,o=raw.v7_26,raw.v7_30;f['hob_owner']=raw.v7_24.gt(0);f['oven_owner']=raw.v7_29.gt(0)
    f['tv_hours']=components.tv_hours;f['tv_owner']=f.tv_hours.gt(0)
    # Harmonized questionnaire frequency classes; native conversion is preserved separately.
    for name,col in [('hob',h),('oven',o)]:f[name+'_hours']=col.map({1:9.,2:5.,3:2.5,4:1.,5:.5}).fillna(0)*47
    f['H_group']=identity.H_group;f['E_group']=identity.E_group
    assert f[BLOCKS+['cool_am','cool_pm','cool_night','washer_cycles','dryer_cycles','dish_cycles','tv_hours','hob_hours','oven_hours']].notna().all().all()
    return f

def prepare():
    from funcs.io_functions import read_istat_data,read_appliances_data
    from funcs.appliance_portfolio import components_2013,components_2021,ratio,intensity,parameters
    from funcs.annual_appliance_stock import a2013,a2021,appliance_rates,delta
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/'input_manifest.json').exists():return
    raw={w:read_istat_data(w)['istat'].sort_index() for w in [2013,2021]}
    params={w:read_appliances_data(w) for w in raw}
    identity={w:pd.read_csv(ROOT/f'output/hourly_weather_rerun_20261118/archetypes_and_appliances_{w}.csv',index_col='id',keep_default_na=False).loc[raw[w].index] for w in raw}
    c13,k13,l13=components_2013(raw[2013],params[2013]);c21,k21,l21=components_2021(raw[2021],params[2021],c13)
    c={2013:c13,2021:c21};cook={2013:k13,2021:k21};large={2013:l13,2021:l21}
    f={w:features(w,raw[w],identity[w],c[w],large[w]) for w in raw}
    groups=[('heat',BLOCKS,'heat_owner'),('cool',['cool_am','cool_pm','cool_night'],'cool_owner'),
      ('washer',['washer_cycles'],'washer_owner'),('dryer',['dryer_cycles'],'dryer_owner'),('dish',['dish_cycles'],'dish_owner'),
      ('tv',['tv_hours'],'tv_owner'),('hob',['hob_hours'],'hob_owner'),('oven',['oven_hours'],'oven_owner')]
    coverage=[];rate=appliance_rates().loc[2013];rse=parameters()['rse']
    for w in raw:
        dest=f[w].copy();audit=pd.DataFrame(index=dest.index)
        for name,cols,owner in groups:
            mapped,donor,fallback=transport(f[w],f[4034-w],cols,owner)
            dest[cols]=mapped;audit[name+'_donor_id']=donor;audit[name+'_matching']=fallback
            for level,ids in fallback[f[w][owner]].groupby(fallback).groups.items():
                coverage.append({'stock_year':w,'behaviour_year':4034-w,'service':name,'matching':level,'households':len(ids),'expansion_weight':float(f[w].loc[ids,'weight'].sum())})
        # Derive the existing appliance-year-2013 component energy, keeping each
        # receiving appliance's performance and all native residuals attached to stock.
        inp=(a2013 if w==2013 else a2021)(raw[w],params[w]);change=delta(inp,rate)
        energy=pd.DataFrame(index=dest.index)
        energy['washer']=(l13.WashingMachine_demand if w==2013 else l21.washing_kwh)+change.washer
        energy['dryer']=(l13.Dryer_demand if w==2013 else l21.drying_kwh)*(intensity('dryer',2013)/107)
        energy['dish']=(l13.Dishwasher_demand if w==2013 else l21.dishwashing_kwh)+change.dishwasher
        app_change=pd.Series(0.,index=dest.index);gain_change=app_change.copy()
        for name,reference in [('washer',float(rate.washer)),('dryer',intensity('dryer',2013)/107),('dish',float(rate.dishwasher))]:
            integrated=raw[w].q_8_17 if w==2013 and name=='washer' else (raw[w].v7_15.eq(1).astype(float) if w==2021 and name=='washer' else 0.)
            activity=f[w][name+'_cycles'];unit=((energy[name]-integrated)/activity.replace(0,np.nan)).fillna(reference)
            assert unit.min()>-1e-7,(w,name,float(unit.min()))
            shift=(dest[name+'_cycles']-activity)*unit
            app_change+=shift;gain_change+=.1*shift
            audit[name+'_unit_kwh_per_cycle']=unit;audit[name+'_delta_kwh']=shift
        # Active and standby TV power stay with the receiving display.
        old=f[w].tv_hours;new=dest.tv_hours
        active=c[w].tv_active*ratio('tv_active',2013,w)*parameters()['rse_normalization']['tv_active'] if 'rse_normalization' in parameters() else None
        anchors=json.loads((ROOT/'output/appliance_portfolio_20261123/input_manifest.json').read_text())['rse_normalization']
        active=c[w].tv_active*ratio('tv_active',2013,w)*anchors['tv_active']
        standby=c[w].tv_standby*ratio('tv_standby',2013,w)
        shift=active*(new/old.replace(0,np.nan)-1).fillna(0)+standby*((24-new)/(24-old).replace(0,np.nan)-1).fillna(0)
        app_change+=shift;gain_change+=shift;audit['tv_delta_kwh']=shift
        # Cooking equipment/fuel stays fixed. Scale native dated energy by the
        # transported, harmonized activity, never by the donor's energy total.
        for fuel in ['Electric','NaturalGas','LPG','Biomass']:
            shift=pd.Series(0.,index=dest.index)
            for name in ['hob','oven']:
                oldenergy=cook[w][name+'_'+fuel]
                if fuel=='Electric' and name=='oven':
                    freq=raw[w].q_8_34 if w==2013 else raw[w].v7_30
                    hours=freq.map({1:9.,2:2. if w==2013 else 5.,3:2.5,4:1.,5:.5}).fillna(0)*47
                    dated=(hours*rse['oven_effective_kw']*ratio('oven_electric',2013,2020)).where(oldenergy.gt(0),0)
                elif fuel in ['Electric','NaturalGas','LPG']:
                    dated=oldenergy*ratio(name+('_electric' if fuel=='Electric' else '_gas'),2013,w)
                else:dated=oldenergy
                move=dated*(dest[name+'_hours']/f[w][name+'_hours'].replace(0,np.nan)-1).fillna(0)
                shift+=move
            dest['cooking_delta_'+fuel]=shift
            if fuel=='Electric':gain_change+=.5*shift
        dest['app_change_full']=app_change;dest['gain_change_full']=gain_change
        # H/E keeps its native group model. Transfer operating changes through its
        # own H/E pools, holding group membership and equipment mix fixed.
        for j,col in enumerate(BLOCKS):
            oldmean=(f[w][col]*f[w].weight).groupby(f[w].H_group).sum()/f[w].weight.groupby(f[w].H_group).sum()
            newmean=(dest[col]*f[w].weight).groupby(f[w].H_group).sum()/f[w].weight.groupby(f[w].H_group).sum()
            adjustment=(newmean-oldmean).reindex(f[w].H_group).set_axis(dest.index)
            dest['he_'+col]=(identity[w][['group_heat_am','group_heat_pm','group_heat_night'][j]]+adjustment).clip(0,8)
        # Full-to-E mapping follows existing model pooling: E means in 2013,
        # expansion-weighted regional shares in 2021.
        pool=f[w].E_group if w==2013 else f[w].region
        wt=pd.Series(1.,index=dest.index) if w==2013 else f[w].weight
        for name in ['app_change_full','gain_change_full']:
            num=(dest[name]*wt).groupby(pool).sum()
            # Store absolute pooled deltas for 2013 and full-app relative deltas
            # for 2021, using the existing H/E portfolio denominator.
            dest['he_'+name]=num.reindex(pool).set_axis(dest.index)/(wt.groupby(pool).sum().reindex(pool).set_axis(dest.index)) if w==2013 else num.reindex(pool).set_axis(dest.index)/((identity[w].full_app_2021*wt).groupby(pool).sum().reindex(pool).set_axis(dest.index))
        f[w].to_csv(DEST/f'native_activity_{w}.csv',index_label='id')
        dest.to_csv(DEST/f'cross_activity_{w}.csv',index_label='id')
        audit.to_csv(DEST/f'behaviour_donors_{w}.csv.gz',index_label='id',compression='gzip')
    pd.DataFrame(coverage).to_csv(DEST/'matching_coverage.csv',index=False)
    meta={'version':VERSION,'stock_years':[2013,2021],'fixed_weather_year':2013,'fixed_appliance_year':2013,
     'households':{str(w):len(raw[w]) for w in raw},'activity_transport':'Expansion-weighted conditional ranks within region and residents (1,2,3,4,5+), among owners. Three-block timing is moved jointly. Deterministic ties use household ID. Fallbacks are audited.',
     'stock':'Buildings, region/province, resident counts, weights, ownership, fuel, capacity, age, controls and native model coefficients/defaults.',
     'behaviour':'Main heating block hours, main cooling block hours, washer/dryer/dishwasher cycles, TV hours, hob/oven use frequency. H/E holds group membership fixed and transfers pooled operating changes.',
     'retained_assumptions':'Frequency-to-season calendars, auxiliary timing, thermostat/control-derived setpoints, room coverage, ventilation, occupancy template, lighting reference hours, wash-temperature mix and calibrated biomass dispatch remain native. Comparable annual measurements for all these behaviours are unavailable or not harmonized here.',
     'identification_limit':'Controlled model decomposition of comparable operating inputs. The stock-associated remainder also contains unseparated household inputs and differences between wave adapters. This is not a causal estimate of all behavioural change.',
     'decomposition':'Two-factor Shapley split of the existing household effect at 2013 weather/appliance/native system settings. Stock=.5[(S21B13-S13B13)+(S21B21-S13B21)]; behaviour=.5[(S13B21-S13B13)+(S21B21-S21B13)].'}
    (DEST/'input_manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)

if __name__=='__main__':prepare()
