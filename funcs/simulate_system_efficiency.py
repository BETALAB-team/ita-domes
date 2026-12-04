"""Fresh paired 8760-hour efficiency runs for the complete 2013 and 2021 stocks.

Efficiencies affect the useful-demand to carrier-input conversion. Both system
settings run the thermal solver; equipment, setpoints and dispatch stay fixed
within each pair. No native endpoint is imposed on the changed-system case.
"""
import argparse,json,time,pickle,logging
from pathlib import Path
import numpy as np
import pandas as pd
from funcs.precompute_portfolio_grid import PortfolioExperiment
from funcs.precompute_assumption_grid import GridExperiment,atomic_npz
from funcs.household_weather_rerun import ROOT,OUTPUT,FUELS,UNIT,save_json
from funcs.hourly_grid_kernels import MONTH_STARTS
from funcs.native_hourly_replay import weather_prepared
from funcs.system_efficiency_inputs import conversion_ratio,parameters

DEST=ROOT/'output/system_efficiency_simulations_20261125'
VERSION='paired-hourly-system-efficiency-v1'

class EfficiencyExperiment(PortfolioExperiment):
 def __init__(self,wave,limit=0):
  super().__init__(wave,limit)
  self.years=(wave,);self.folder=DEST/(f'probe_{wave}' if limit else str(wave));self.folder.mkdir(parents=True,exist_ok=True)
  self.parameters=parameters();self.limit=limit;self.services=None
  from funcs.io_functions import read_istat_data
  self.survey=read_istat_data(wave)['istat']

 def begin(self,province):
  self.province=province;self.started=time.time();self.last_save=self.started;self.solver_years=0
  self.done=set();self.records=[];self.coefficients=[];self.maximum_thermal_difference=0.
  self.cube=np.zeros((2,2,2,12,6));self.heating=np.zeros((2,2,2,12))
  partial=self.folder/f'{province}_partial.pickle'
  if partial.exists():
   with partial.open('rb') as f:d=pickle.load(f)
   assert d['version']==VERSION
   for key in ['done','records','coefficients','cube','heating','solver_years','maximum_thermal_difference']:setattr(self,key,d[key])

 def checkpoint(self):
  d={k:getattr(self,k) for k in ['done','records','coefficients','cube','heating','solver_years','maximum_thermal_difference']};d['version']=VERSION
  path=self.folder/f'{self.province}_partial.pickle';tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as f:pickle.dump(d,f,protocol=pickle.HIGHEST_PROTOCOL)
  tmp.replace(path);self.last_save=time.time()
  save_json({'wave':self.wave,'province':self.province,'households':len(self.done),'solver_years':self.solver_years,'elapsed_seconds':time.time()-self.started,'complete':False},self.folder/f'{self.province}_progress.json')

 def finish_house(self,key):
  self.done.add(int(key))
  if time.time()-self.last_save>45:self.checkpoint()
  if len(self.done)%20==0:print('EFFICIENCY',self.wave,self.province,len(self.done),'seconds',round(time.time()-self.started,1),flush=True)

 def ratio(self,key,row,fuel,service,*,generation=None,aux=False,curve=None):
  value,audit=conversion_ratio(row,self.wave,fuel,service,generation=generation,aux=aux,curve=curve)
  self.coefficients.append({'id':int(key),'wave':self.wave,'service':service,'auxiliary':aux,'fuel':fuel,**audit})
  return value

 def record(self,key,arm,scenario,pair,heat,weight,group,region):
  assert pair.shape==(2,12,6) and np.isfinite(pair).all() and pair.min()>-1e-7
  ai=0 if arm=='full' else 1;si=0 if scenario=='provincial' else 1
  self.cube[:,ai,si]+=pair*(weight/UNIT);self.heating[:,ai,si]+=heat*(weight/UNIT)
  row={'id':int(key),'survey_year':self.wave,'weather_year':self.wave,'appliance_year':self.wave,'province':self.province,
       'region':int(region),'approach':arm,'scenario':scenario,'weight':float(weight),'H_group':group.H_group,'E_group':group.E_group,
       'useful_heating_native_kwh':float(heat[0].sum()),'useful_heating_changed_kwh':float(heat[1].sum())}
  for j,f in enumerate(FUELS):
   row['native_'+f]=float(pair[0,:,j].sum());row['system_2021_'+f]=float(pair[1,:,j].sum());row['change_'+f]=float((pair[1,:,j]-pair[0,:,j]).sum())
  self.records.append(row)

 def finish_province(self,province):
  expected=min(self.limit,int(self.counts[province])) if self.limit else int(self.counts[province]);assert len(self.done)==expected,(province,len(self.done),expected)
  assert len(self.records)==expected*4
  error=None
  if not self.limit:
   with np.load(ROOT/f'output/assumption_explorer_20261119/portfolio_grid/{self.wave}/{province}.npz') as old:
    target=old['monthly'][1 if self.wave==2013 else 0,:,:,self.wave-2010,self.wave-2010]
   error=float(np.max(np.abs(self.cube[0]-target)))
   np.testing.assert_allclose(self.cube[0],target,atol=1e-6,rtol=1e-8,err_msg=f'Fresh {self.wave} native controls differ: {province}')
  np.testing.assert_allclose(self.heating[0],self.heating[1],rtol=1e-12,atol=1e-10)
  self.checkpoint()
  frame=pd.DataFrame(self.records);frame.to_csv(self.folder/f'{province}_households.csv.gz',index=False,compression='gzip')
  pd.DataFrame(self.coefficients).drop_duplicates(['id','service','auxiliary','fuel','curve']).to_csv(self.folder/f'{province}_coefficients.csv.gz',index=False,compression='gzip')
  atomic_npz(self.folder/f'{province}.npz',monthly=self.cube,heating=self.heating,ids=np.array(sorted(self.done)),version=np.array(VERSION))
  save_json({'complete':not bool(self.limit),'wave':self.wave,'province':province,'households':len(self.done),'annual_paired_rows':len(frame),
    'solver_years':self.solver_years,'native_monthly_max_error_ktoe':error,'maximum_useful_heat_pair_difference':self.maximum_thermal_difference,
    'elapsed_seconds':time.time()-self.started,'version':VERSION},self.folder/f'{province}.json')
  print('EFFICIENCY COMPLETED',self.wave,province,len(self.done),round(time.time()-self.started,1),'native_error',error,flush=True)

 def sweep_2013(self,key,zone,baseline,weathers,cti,fallback,usage,he_usage,group,before,appliances,water_load,dhw_degree,target_temperature,conversions,biomass):
  row=self.survey.loc[key];i=self.position[int(key)];y=self.wave-2010;eg=group.E_group
  extra=self.cooking_delta[i,y];app=self.corrected_app.at[key]+self.app_delta[1,i,y]
  he_app=self.group_corrected.at[eg]+self.group_app_delta[1].loc[eg].iloc[y]
  shift=group.big_2013-self.reference_delta.at[key]-appliances['Big Appliances Demand MOIRAE (kWh/y)']
  gain=usage['appliances'].sum()+1000*(.1*shift+self.gain_delta[1,i,y]+.5*extra[0])
  assert gain>=-1e-7
  wm=np.add.reduceat(water_load,MONTH_STARTS)/water_load.sum() if water_load.sum()>0 else np.zeros(12)
  cool=np.asarray(usage['schedule_set_cooling'])<30;cw=cool/cool.sum() if cool.any() else self.profile;cm=np.add.reduceat(cw,MONTH_STARTS)
  fixed=np.zeros((12,6));fixed[:,0]=(before.cooking_el_kWh+before.ahu_el_kWh)*self.month_profile
  for j,f in [(1,'cooking_gas_kWh'),(2,'cooking_gpl_kWh'),(3,'cooking_biomass_kWh')]:fixed[:,j]=before[f]*self.month_profile
  fixed+=extra[None,:]*self.month_profile[:,None]
  (fuel,factor),(water_fuel,water_factor)=conversions[False]
  heat_ratio=self.ratio(key,row,fuel,'heat',generation=self.services['eff_generation'])
  water_ratio=self.ratio(key,row,water_fuel,'water',generation=self.services['dhw_eff_generation'])
  cool_ratio=self.ratio(key,row,'Electric','cool')
  secondary={}
  if biomass is not None:
   for kind in ['wood','pellet']:secondary[kind]=self.ratio(key,row,'Biomass','heat',generation=biomass[kind+'_efficiency'],aux=True,curve=kind+'_stove')
  weights=np.zeros((8760,3));weights[:,0]=1.
  if biomass is not None:weights[:,1]=biomass['wood_fraction'];weights[:,2]=biomass['pellet_fraction']
  for scenario,weather in [('provincial',weathers[self.wave])]+([('era5_30',cti)] if fallback else []):
   prepared=weather_prepared(baseline,zone,weather);water=dhw_degree*(target_temperature-weather.general_data['average_out_air_db_temperature'])
   for arm,a,g,use in [('full',app,gain,usage),('reduced',he_app,gain*he_app/app,he_usage)]:
    # Two independent states have the same thermal inputs. Conversion differs below.
    stats=self.call(prepared,usage,use['schedule_set_heating'],usage['schedule_set_cooling'],np.array([g,g]),weights,weather,zone._volume,True)
    self.maximum_thermal_difference=max(self.maximum_thermal_difference,float(np.max(abs(stats[0]-stats[1]))))
    pair=np.broadcast_to(fixed,(2,12,6)).copy();pair[:,:,0]+=a*self.month_profile
    heat=stats[:,:,0]/1000
    for mode in range(2):
     pair[mode,:,0]+=before.cooling_el_kWh*cm*(cool_ratio if mode else 1.)
     main=stats[mode,:,0]+stats[mode,:,3]-stats[mode,:,1]-stats[mode,:,2]
     if fuel in FUELS:pair[mode,:,FUELS.index(fuel)]+=main*factor*(heat_ratio if mode else 1.)
     if water_fuel in FUELS:pair[mode,:,FUELS.index(water_fuel)]+=water*wm*water_factor*(water_ratio if mode else 1.)
     if biomass is not None:
      for n,kind in enumerate(['wood','pellet'],1):pair[mode,:,3]+=stats[mode,:,n]*biomass[kind+'_input_factor']*(secondary[kind] if mode else 1.)
    for target in ([scenario,'era5_30'] if scenario=='provincial' and not fallback else [scenario]):self.record(key,arm,target,pair,heat,float(before.coeff),group,int(row.reg))
  self.finish_house(key)

 def sweep_2021(self,key,zone,baseline,weathers,cti,fallback,usage,group,row,system,cooking,main,auxiliary,reduced_main,he_temperature,split):
  i=self.position[int(key)];y=self.wave-2010;extra=self.cooking_delta[i,y]
  apps=[self.native_app.at[key]+self.app_delta[0,i,y],group.he_app_2021+self.he_app_delta[i,y]]
  gains=[(self.native_gain.at[key]+self.gain_delta[0,i,y]+.5*extra[0])*1000,(group.he_gain_2021+self.he_gain_delta[i,y]+.5*extra[0])*1000]
  base=np.column_stack([self.month_profile*cooking.get(f,0.) for f in FUELS]);base[:,5]+=self.month_profile*cooking.get('UnknownCentral',0.)
  base+=extra[None,:]*self.month_profile[:,None];ratios={}
  for service in ['heat','heat_aux','dhw','dhw_aux']:
   aux=service.endswith('aux');water=service.startswith('dhw');kind=row[('v4_12_new' if aux else 'v4_0') if water else ('v3_10_new' if aux else 'v3_0')]
   network=.88 if kind==1 else (.94 if kind==2 else 1.)
   ratios[service]=self.ratio(key,row,system[service+'_fuel'],'water' if water else 'heat',aux=aux,generation=float(system[service+'_performance'])/network)
  cooling_ratio=self.ratio(key,row,'Electric','cool');portable_aux_ratio=self.ratio(key,row,'Electric','cool',aux=True,curve='cool_portable')
  water=system.dhw_useful_kwh*(1-system.dhw_solar_share)
  bases=np.broadcast_to(base,(2,12,6)).copy()
  for service,share in [('dhw',1-system.dhw_aux_share),('dhw_aux',system.dhw_aux_share)]:
   fuel=system[service+'_fuel'];fuel='DH' if fuel=='UnknownCentral' else fuel
   if fuel in FUELS:
    amount=water*share/system[service+'_performance']*self.month_hours/8760
    bases[0,:,FUELS.index(fuel)]+=amount;bases[1,:,FUELS.index(fuel)]+=amount*ratios[service]
  for scenario,weather in [('provincial',weathers[self.wave])]+([('era5_30',cti)] if fallback else []):
   prepared=weather_prepared(baseline,zone,weather)
   for ai,arm in enumerate(['full','reduced']):
    active_main=main if ai==0 else reduced_main
    af=np.where((system.heat_aux_fuel!='None')&auxiliary,np.where(active_main,.5,1.),0.)
    values=np.zeros((2,12,4));heat=np.zeros((2,12))
    for share,mc,ac,active in split:
     target=np.minimum(np.where(mc,25. if row.v5_0==1 else 26.,40.),np.where(ac,25. if row.v5_8_new==1 else 26.,40.))
     aux_portable=ac&~mc&(row.v5_8_new in (3,5))
     for mode in range(2):
      weights=np.empty((8760,3));weights[:,0]=share*(row.v3_0>0)*(1-af)*(1-system.heat_solar_share)/1000;weights[:,1]=share*(row.v3_0>0)*af/1000
      weights[:,2]=share*active/np.where(aux_portable,2.2,system.cool_eer)/1000
      if mode:weights[:,2]*=np.where(aux_portable,portable_aux_ratio,cooling_ratio)
      result=self.call(prepared,usage,usage['schedule_set_heating'] if ai==0 else he_temperature,target,np.array([gains[ai]]),weights,weather,zone._volume,False)[0]
      values[mode]+=result
    self.maximum_thermal_difference=max(self.maximum_thermal_difference,float(np.max(abs(values[0,:,:2]-values[1,:,:2]))))
    heat=values[:,:,:2].sum(axis=2);pair=bases.copy();pair[:,:,0]+=apps[ai]*self.month_profile+values[:,:,2]
    for j,service in enumerate(['heat','heat_aux']):
     fuel=system[service+'_fuel'];fuel='DH' if fuel=='UnknownCentral' else fuel
     if fuel in FUELS:
      pair[0,:,FUELS.index(fuel)]+=values[0,:,j]/system[service+'_performance']
      pair[1,:,FUELS.index(fuel)]+=values[1,:,j]/system[service+'_performance']*ratios[service]
    for target in ([scenario,'era5_30'] if scenario=='provincial' and not fallback else [scenario]):self.record(key,arm,target,pair,heat,float(row.PESO),group,int(row.reg))
  self.finish_house(key)

def weather(province,wave):
 from eureca_building.weather import WeatherFile
 return {wave:WeatherFile(str(ROOT/f'output/weather/era5_provinces_adjusted/{wave}/{province}_{wave}_ERA5.epw'),year=2023,time_steps=1,azimuth_subdivisions=8,height_subdivisions=4)}

def work(wave,provinces=None,limit=0):
 import msvcrt
 from funcs import household_weather_rerun as h13,household_weather_2021 as h21
 e=EfficiencyExperiment(wave,limit);h13.annual_weather=lambda p:weather(p,wave);h21.annual_weather=h13.annual_weather
 original=h13.input_factor
 def capture(services,*args,**kwargs):e.services=services;return original(services,*args,**kwargs)
 h13.input_factor=capture
 locks=e.folder/'_locks';locks.mkdir(exist_ok=True)
 for province in provinces or sorted(e.counts,key=lambda p:(-int(e.counts[p]),p)):
  if (e.folder/f'{province}.json').exists() and not limit:continue
  with (locks/f'{province}.lock').open('a+b') as f:
   if f.seek(0,2)==0:f.write(b'0');f.flush()
   f.seek(0)
   try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
   except OSError:continue
   try:
    if (e.folder/f'{province}.json').exists() and not limit:continue
    e.begin(province);(h13.work_2013 if wave==2013 else h21.work)(province,limit,experiment=e)
   finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def collect():
 result={};cube=[];coverage={};validation=[]
 for wave,count in [(2013,20000),(2021,54069)]:
  files=sorted((DEST/str(wave)).glob('??.npz'));assert len(files)==110,(wave,len(files))
  total=np.zeros((2,2,2,12,6));ids=[];records=[];coefficients=[]
  for path in files:
   with np.load(path) as f:assert str(f['version'])==VERSION;total+=f['monthly'];ids.extend(f['ids'].tolist())
   validation.append(json.loads(path.with_suffix('.json').read_text()))
   records.append(pd.read_csv(path.with_name(path.stem+'_households.csv.gz'),keep_default_na=False))
   coefficients.append(pd.read_csv(path.with_name(path.stem+'_coefficients.csv.gz'),keep_default_na=False))
  assert len(ids)==len(set(ids))==count
  frame=pd.concat(records,ignore_index=True);assert len(frame)==count*4
  frame.to_csv(DEST/f'households_{wave}_full_and_he.csv.gz',index=False,compression='gzip')
  pd.concat(coefficients,ignore_index=True).to_csv(DEST/f'efficiency_coefficients_{wave}.csv.gz',index=False,compression='gzip')
  for (arm,scenario),group in frame.groupby(['approach','scenario']):
   ai=0 if arm=='full' else 1;si=0 if scenario=='provincial' else 1
   for mode,prefix in [(0,'native_'),(1,'system_2021_')]:
    values=group[[prefix+f for f in FUELS]].mul(group.weight,axis=0).sum().to_numpy()/UNIT
    np.testing.assert_allclose(values,total[mode,ai,si].sum(axis=0),rtol=1e-11,atol=1e-8)
  cube.append(total);coverage[str(wave)]=count
 output=np.stack(cube);np.save(DEST/'national_monthly.npy',output)
 annual=[];monthly=[]
 for wi,wave in enumerate([2013,2021]):
  for mode,arm,scenario in np.ndindex(2,2,2):
   for fuel,f in enumerate(FUELS):
    key={'survey_year':wave,'weather_year':wave,'appliance_year':wave,'efficiency':'native' if mode==0 else 'EIA 2021','approach':['full','reduced'][arm],'scenario':['provincial','era5_30'][scenario],'carrier':f}
    annual.append({**key,'model_ktoe':float(output[wi,mode,arm,scenario,:,fuel].sum())})
    for month in range(12):monthly.append({**key,'month':month+1,'model_ktoe':float(output[wi,mode,arm,scenario,month,fuel])})
 pd.DataFrame(annual).to_csv(DEST/'national_annual_carriers.csv',index=False);pd.DataFrame(monthly).to_csv(DEST/'national_monthly_carriers.csv',index=False)
 save_json({'complete':True,'version':VERSION,'households':coverage,'fresh_simulation_controls_max_error_ktoe':max(v['native_monthly_max_error_ktoe'] for v in validation),
  'paired_useful_heating_max_difference':max(v['maximum_useful_heat_pair_difference'] for v in validation),'solver_years':sum(v['solver_years'] for v in validation),
  'shape':list(output.shape),'cases':['2013 native','2013 inputs with 2021 system efficiency','2021 native','2021 inputs with 2021 system efficiency'],
  'source_parameters':str(ROOT/'resources/HVAC_data/system_efficiency_eia_2024.json'),'method':parameters()['method']},DEST/'manifest.json')
 print(json.dumps({'complete':True,'coverage':coverage,'annual_rows':len(annual)}),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['work','collect']);p.add_argument('--wave',type=int,choices=[2013,2021]);p.add_argument('--provinces',nargs='+');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
 work(a.wave,a.provinces,a.limit) if a.action=='work' else collect()
