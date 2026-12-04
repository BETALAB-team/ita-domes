"""Complete-stock hourly counterfactuals separating stock and operating activity.

Four stock/behaviour corners, with 2013 weather, 2013 appliance performance and
native system conversion. Full and H/E, all provincial and original proxy files.
"""
import argparse,json,pickle,time,logging
import numpy as np
import pandas as pd
from funcs.simulate_system_efficiency import EfficiencyExperiment
from funcs.household_behaviour_inputs import DEST,VERSION,prepare,BLOCKS,ROOT
from funcs.household_weather_rerun import OUTPUT,FUELS,UNIT,save_json
from funcs.precompute_assumption_grid import atomic_npz
from funcs.hourly_grid_kernels import MONTH_STARTS
from funcs.native_hourly_replay import weather_prepared

class BehaviourExperiment(EfficiencyExperiment):
 def __init__(self,wave,limit=0):
  super().__init__(wave,limit);self.years=(2013,)
  self.folder=DEST/(f'probe_{wave}' if limit else str(wave));self.folder.mkdir(exist_ok=True,parents=True)
  self.native_activity=pd.read_csv(DEST/f'native_activity_{wave}.csv',index_col='id',keep_default_na=False)
  self.cross_activity=pd.read_csv(DEST/f'cross_activity_{wave}.csv',index_col='id',keep_default_na=False)
  if wave==2013:
   from funcs.io_functions import read_appliances_data
   from classes.Appliances import loadCooling
   params=read_appliances_data(2013)
   changed=self.survey.copy()
   changed[['q_5_8A','q_5_8B','q_5_8C']]=self.cross_activity[['cool_am','cool_pm','cool_night']].reindex(changed.index).to_numpy()
   self.native_cooling=loadCooling(self.survey.copy(),params['db_cool'],params['db_cool_cor']).EE_demand_cool
   self.changed_cooling=loadCooling(changed,params['db_cool'],params['db_cool_cor']).EE_demand_cool

 def begin(self,province):
  self.province=province;self.started=time.time();self.last_save=self.started;self.solver_years=0
  self.done=set();self.records=[];self.cube=np.zeros((2,2,2,12,6));self.heating=np.zeros((2,2,2,12))
  p=self.folder/f'{province}_partial.pickle'
  if p.exists():
   with p.open('rb') as f:d=pickle.load(f)
   assert d['version']==VERSION
   for k in ['done','records','cube','heating','solver_years']:setattr(self,k,d[k])

 def checkpoint(self):
  d={k:getattr(self,k) for k in ['done','records','cube','heating','solver_years']};d['version']=VERSION
  path=self.folder/f'{self.province}_partial.pickle';tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as f:pickle.dump(d,f,protocol=pickle.HIGHEST_PROTOCOL)
  tmp.replace(path);self.last_save=time.time()
  save_json({'wave':self.wave,'province':self.province,'households':len(self.done),'solver_years':self.solver_years,'complete':False},self.folder/f'{self.province}_progress.json')

 def record(self,key,arm,scenario,pair,heat,weight,group,region):
  assert pair.shape==(2,12,6) and np.isfinite(pair).all() and pair.min()>-1e-6,(key,float(pair.min()))
  ai=0 if arm=='full' else 1;si=0 if scenario=='provincial' else 1
  self.cube[:,ai,si]+=pair*(weight/UNIT);self.heating[:,ai,si]+=heat*(weight/UNIT)
  r={'id':int(key),'stock_year':self.wave,'weather_year':2013,'appliance_year':2013,'system_setting':'native',
   'province':self.province,'region':int(region),'approach':arm,'scenario':scenario,'weight':float(weight),'H_group':group.H_group,'E_group':group.E_group,
   'native_behaviour_year':self.wave,'cross_behaviour_year':4034-self.wave,
   'heating_native_kwh':float(heat[0].sum()),'heating_cross_kwh':float(heat[1].sum())}
  for j,f in enumerate(FUELS):r['native_'+f]=float(pair[0,:,j].sum());r['cross_'+f]=float(pair[1,:,j].sum())
  self.records.append(r)

 def finish_province(self,province):
  expected=min(self.limit,int(self.counts[province])) if self.limit else int(self.counts[province]);assert len(self.done)==expected
  assert len(self.records)==expected*4
  error=None
  if not self.limit:
   with np.load(ROOT/f'output/assumption_explorer_20261119/portfolio_grid/{self.wave}/{province}.npz') as f:target=f['monthly'][1 if self.wave==2013 else 0,:,:,3,3]
   error=float(np.max(abs(self.cube[0]-target)))
   np.testing.assert_allclose(self.cube[0],target,rtol=1e-8,atol=1e-6,err_msg=f'Native stock/behaviour control differs: {self.wave}/{province}')
  self.checkpoint();pd.DataFrame(self.records).to_csv(self.folder/f'{province}_households.csv.gz',index=False,compression='gzip')
  atomic_npz(self.folder/f'{province}.npz',monthly=self.cube,heating=self.heating,ids=np.array(sorted(self.done)),version=np.array(VERSION))
  save_json({'complete':not bool(self.limit),'stock_year':self.wave,'province':province,'households':expected,'solver_years':self.solver_years,
   'native_monthly_max_error_ktoe':error,'elapsed_seconds':time.time()-self.started,'version':VERSION},self.folder/f'{province}.json')
  print('BEHAVIOUR COMPLETE',self.wave,province,expected,'seconds',round(time.time()-self.started,1),'control_error',error,flush=True)

 def sweep_2013(self,key,zone,baseline,weathers,cti,fallback,usage,he_usage,group,before,appliances,water_load,dhw_degree,target_temperature,conversions,biomass):
  from classes.EndUse import User
  from funcs.he_group_swap import fractional_heating
  a0=self.native_activity.loc[key];b=self.cross_activity.loc[key];i=self.position[int(key)];y=3;eg=group.E_group
  extra=self.cooking_delta[i,y];app=self.corrected_app.at[key]+self.app_delta[1,i,y]
  heapp=self.group_corrected.at[eg]+self.group_app_delta[1].loc[eg].iloc[y]
  shift=group.big_2013-self.reference_delta.at[key]-appliances['Big Appliances Demand MOIRAE (kWh/y)']
  gain=usage['appliances'].sum()+1000*(.1*shift+self.gain_delta[1,i,y]+.5*extra[0])
  apps=[[app,app+b.app_change_full],[heapp,heapp+b.he_app_change_full]]
  gains=[[gain,gain+1000*b.gain_change_full],[gain*heapp/app,gain*heapp/app+1000*b.he_gain_change_full]]
  use_cross={**usage};he_cross={**he_usage};user=User(str(key))
  heat=np.asarray(usage['schedule_set_heating']);winter=heat>0
  if winter.any():
   row=self.survey.loc[key]
   offset=2. if row.q_3_0 in (1,2) and (row.q_2_32C==1 or row.q_2_32D==1) else 0.
   lo=(18. if row.q_3_13_2==1 or row.q_3_13_3==1 or row.q_3_19_6==1 else 10.)+offset;hi=21.+offset
   use_cross['schedule_set_heating'],_=fractional_heating(user,heat,b[BLOCKS].to_numpy(dtype=float),key,(lo,hi))
   # Existing H/E setpoints (10,21) and group membership stay fixed.
   he_cross['schedule_set_heating'],_=fractional_heating(user,he_usage['schedule_set_heating'],b[['he_'+c for c in BLOCKS]].to_numpy(dtype=float),key,(10,21))
  oldcool=np.asarray(usage['schedule_set_cooling']);active_days=(oldcool.reshape(365,24)<30).any(axis=1)
  newcool=oldcool.reshape(365,24).copy();pattern=user.create_prof(*b[['cool_am','cool_pm','cool_night']],key)
  if active_days.any():newcool[active_days]=40-pattern*(40-float(oldcool.min()))
  elif pattern.any() and self.survey.at[key,'q_5_7'] in (1,2,3):
   # A zero native on-time has no active days to reuse. Construct the stock's
   # native weekly schedule explicitly when transported operating hours are positive.
   from funcs.aux_functions import fascia_climatica
   data=self.survey.loc[key].to_dict();data.update(id=int(key),Fascia_clima=fascia_climatica(int(a0.region)))
   for col,v in zip(['q_5_8A','q_5_8B','q_5_8C'],b[['cool_am','cool_pm','cool_night']]):data[col]=v
   state=np.random.get_state()
   try:
    np.random.seed(int(key));user.substitute_istat_coolingTSP(data);newcool=user.coolingTSP.reshape(365,24)
   finally:np.random.set_state(state)
  newcool=newcool.ravel()
  np.testing.assert_allclose(self.native_cooling.at[key],before.cooling_el_kWh,rtol=1e-10,atol=1e-7)
  wm=np.add.reduceat(water_load,MONTH_STARTS)/water_load.sum() if water_load.sum()>0 else np.zeros(12)
  base=np.zeros((12,6));base[:,0]=(before.cooking_el_kWh+before.ahu_el_kWh)*self.month_profile
  for j,col in [(1,'cooking_gas_kWh'),(2,'cooking_gpl_kWh'),(3,'cooking_biomass_kWh')]:base[:,j]=before[col]*self.month_profile
  base+=extra[None,:]*self.month_profile[:,None]
  change=np.array([b.get('cooking_delta_'+f,0.) for f in FUELS])
  (fuel,factor),(wf,wfactor)=conversions[False]
  weights=np.zeros((8760,3));weights[:,0]=1.
  if biomass is not None:weights[:,1]=biomass['wood_fraction'];weights[:,2]=biomass['pellet_fraction']
  for scenario,weather in [('provincial',weathers[2013])]+([('era5_30',cti)] if fallback else []):
   prepared=weather_prepared(baseline,zone,weather);water=dhw_degree*(target_temperature-weather.general_data['average_out_air_db_temperature'])
   for ai,arm in enumerate(['full','reduced']):
    pair=np.broadcast_to(base,(2,12,6)).copy();pair[1]+=change[None,:]*self.month_profile[:,None];heats=np.zeros((2,12))
    for mode,use in enumerate([(usage if ai==0 else he_usage),(use_cross if ai==0 else he_cross)]):
     cool=oldcool if mode==0 else newcool
     assert gains[ai][mode]>=0 and apps[ai][mode]>=0,(key,arm,mode,gains[ai][mode],apps[ai][mode])
     stats=self.call(prepared,usage,use['schedule_set_heating'],cool,np.array([gains[ai][mode]]),weights,weather,zone._volume,True)[0]
     heats[mode]=stats[:,0]/1000;pair[mode,:,0]+=apps[ai][mode]*self.month_profile
     cw=cool<30;cw=cw/cw.sum() if cw.any() else self.profile
     pair[mode,:,0]+=(self.changed_cooling.at[key] if mode else before.cooling_el_kWh)*np.add.reduceat(cw,MONTH_STARTS)
     main=stats[:,0]+stats[:,3]-stats[:,1]-stats[:,2]
     if fuel in FUELS:pair[mode,:,FUELS.index(fuel)]+=main*factor
     if wf in FUELS:pair[mode,:,FUELS.index(wf)]+=water*wm*wfactor
     if biomass is not None:pair[mode,:,3]+=stats[:,1]*biomass['wood_input_factor']+stats[:,2]*biomass['pellet_input_factor']
    for target in ([scenario,'era5_30'] if scenario=='provincial' and not fallback else [scenario]):self.record(key,arm,target,pair,heats,float(before.coeff),group,int(a0.region))
  self.finish_house(key)

 def sweep_2021(self,key,zone,baseline,weathers,cti,fallback,usage,group,row,system,cooking,main,auxiliary,reduced_main,he_temperature,split):
  from classes.EndUse import User
  from funcs.stock_2021 import seasonal_operation
  from funcs.aux_functions import fascia_climatica
  from funcs.coupled_2021 import room_schedules
  from funcs.sensitivity_2021 import ROOMS
  b=self.cross_activity.loc[key];i=self.position[int(key)];extra=self.cooking_delta[i,3]
  apps0=[self.native_app.at[key]+self.app_delta[0,i,3],group.he_app_2021+self.he_app_delta[i,3]]
  gains0=[(self.native_gain.at[key]+self.gain_delta[0,i,3]+.5*extra[0])*1000,(group.he_gain_2021+self.he_gain_delta[i,3]+.5*extra[0])*1000]
  apps=[[apps0[0],apps0[0]+b.app_change_full],[apps0[1],apps0[1]+group.he_app_2021*b.he_app_change_full]]
  gains=[[gains0[0],gains0[0]+1000*b.gain_change_full],[gains0[1],gains0[1]+1000*group.he_app_2021*b.he_gain_change_full]]
  user=User(str(key));climate=fascia_climatica(row.reg)
  newmain=seasonal_operation(user,b[BLOCKS].to_numpy(dtype=float),row.v3_7,user.periodi_risc[climate],key,fractional=True)
  newhe=seasonal_operation(user,b[['he_'+c for c in BLOCKS]].to_numpy(dtype=float),row.v3_7,user.periodi_risc[climate],key,fractional=True)
  winter=np.repeat(np.r_[np.ones(user.periodi_risc[climate][0]),np.zeros(user.periodi_risc[climate][1]-user.periodi_risc[climate][0]),np.ones(365-user.periodi_risc[climate][1])],24)
  setback=18. if row.v3_9a==1 or row.v3_9b==1 else 10.
  newtemps=[np.where(on|auxiliary,21.,setback*winter*(row.v3_0>0)*(row.v3_7!=6)) for on in [newmain,newhe]]
  newcool=seasonal_operation(user,b[['cool_am','cool_pm','cool_night']].to_numpy(dtype=float),row.v5_6,user.periodi_raff[climate],key,cooling=True,fractional=True)
  # Auxiliary cooling is retained; recover it from the existing room partitions.
  auxcool=np.logical_or.reduce([p[2] for p in split]);newsplit=room_schedules((newcool,auxcool),row.v5_0,row.v5_8_new,ROOMS[row.v1_8_mfr])
  base=np.column_stack([self.month_profile*cooking.get(f,0.) for f in FUELS]);base[:,5]+=self.month_profile*cooking.get('UnknownCentral',0.)
  base+=extra[None,:]*self.month_profile[:,None]
  water=system.dhw_useful_kwh*(1-system.dhw_solar_share)
  for svc,share in [('dhw',1-system.dhw_aux_share),('dhw_aux',system.dhw_aux_share)]:
   fuel=system[svc+'_fuel'];fuel='DH' if fuel=='UnknownCentral' else fuel
   if fuel in FUELS:base[:,FUELS.index(fuel)]+=water*share/system[svc+'_performance']*self.month_hours/8760
  change=np.array([b.get('cooking_delta_'+f,0.) for f in FUELS])
  for scenario,weather in [('provincial',weathers[2013])]+([('era5_30',cti)] if fallback else []):
   prepared=weather_prepared(baseline,zone,weather)
   for ai,arm in enumerate(['full','reduced']):
    pair=np.broadcast_to(base,(2,12,6)).copy();pair[1]+=change[None,:]*self.month_profile[:,None];heats=np.zeros((2,12))
    for mode in range(2):
     active_main=(main if ai==0 else reduced_main) if mode==0 else (newmain if ai==0 else newhe)
     temp=(usage['schedule_set_heating'] if ai==0 else he_temperature) if mode==0 else newtemps[ai]
     af=np.where((system.heat_aux_fuel!='None')&auxiliary,np.where(active_main,.5,1.),0.)
     values=np.zeros((12,4))
     assert gains[ai][mode]>=0 and apps[ai][mode]>=0,(key,arm,mode,gains[ai][mode],apps[ai][mode])
     for share,mc,ac,active in (split if mode==0 else newsplit):
      target=np.minimum(np.where(mc,25. if row.v5_0==1 else 26.,40.),np.where(ac,25. if row.v5_8_new==1 else 26.,40.))
      weights=np.empty((8760,3));weights[:,0]=share*(row.v3_0>0)*(1-af)*(1-system.heat_solar_share)/1000;weights[:,1]=share*(row.v3_0>0)*af/1000
      weights[:,2]=share*active/np.where(ac&~mc&(row.v5_8_new in (3,5)),2.2,system.cool_eer)/1000
      values+=self.call(prepared,usage,temp,target,np.array([gains[ai][mode]]),weights,weather,zone._volume,False)[0]
     heats[mode]=values[:,:2].sum(axis=1);pair[mode,:,0]+=apps[ai][mode]*self.month_profile+values[:,2]
     for j,svc in enumerate(['heat','heat_aux']):
      fuel=system[svc+'_fuel'];fuel='DH' if fuel=='UnknownCentral' else fuel
      if fuel in FUELS:pair[mode,:,FUELS.index(fuel)]+=values[:,j]/system[svc+'_performance']
    for target in ([scenario,'era5_30'] if scenario=='provincial' and not fallback else [scenario]):self.record(key,arm,target,pair,heats,float(row.PESO),group,int(row.reg))
  self.finish_house(key)

def weather(province,wave):
 from eureca_building.weather import WeatherFile
 return {y:WeatherFile(str(ROOT/f'output/weather/era5_provinces_adjusted/{y}/{province}_{y}_ERA5.epw'),year=2023,time_steps=1,azimuth_subdivisions=8,height_subdivisions=4) for y in sorted({2013,wave})}

def work(wave,provinces=None,limit=0):
 import msvcrt
 from funcs import household_weather_rerun as h13,household_weather_2021 as h21
 prepare();e=BehaviourExperiment(wave,limit);h13.annual_weather=lambda p:weather(p,wave);h21.annual_weather=h13.annual_weather
 locks=e.folder/'_locks';locks.mkdir(exist_ok=True)
 for province in provinces or sorted(e.counts,key=lambda p:(-int(e.counts[p]),p)):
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
 cubes=[];checks=[];coverage={};annual=[];monthly=[]
 for wave,count in [(2013,20000),(2021,54069)]:
  files=sorted((DEST/str(wave)).glob('??.npz'));assert len(files)==110
  total=np.zeros((2,2,2,12,6));ids=[];records=[]
  for p in files:
   with np.load(p) as f:assert str(f['version'])==VERSION;total+=f['monthly'];ids.extend(f['ids'].tolist())
   checks.append(json.loads(p.with_suffix('.json').read_text()));records.append(pd.read_csv(p.with_name(p.stem+'_households.csv.gz'),keep_default_na=False))
  assert len(ids)==len(set(ids))==count
  frame=pd.concat(records,ignore_index=True);assert len(frame)==count*4
  frame.to_csv(DEST/f'households_stock_{wave}_full_and_he.csv.gz',index=False,compression='gzip')
  for (arm,scenario),g in frame.groupby(['approach','scenario']):
   ai=['full','reduced'].index(arm);si=['provincial','era5_30'].index(scenario)
   for mode,prefix in [(0,'native_'),(1,'cross_')]:
    values=g[[prefix+f for f in FUELS]].mul(g.weight,axis=0).sum().to_numpy()/UNIT
    np.testing.assert_allclose(values,total[mode,ai,si].sum(axis=0),atol=1e-8,rtol=1e-11)
  cubes.append(total);coverage[str(wave)]=count
  for mode,ai,si in np.ndindex(2,2,2):
   for j,fuel in enumerate(FUELS):
    key={'stock_year':wave,'behaviour_year':wave if mode==0 else 4034-wave,'weather_year':2013,'appliance_year':2013,'system_setting':'native','approach':['full','reduced'][ai],'scenario':['provincial','era5_30'][si],'carrier':fuel}
    annual.append({**key,'model_ktoe':float(total[mode,ai,si,:,j].sum())})
    for m in range(12):monthly.append({**key,'month':m+1,'model_ktoe':float(total[mode,ai,si,m,j])})
 np.save(DEST/'national_monthly.npy',np.stack(cubes));pd.DataFrame(annual).to_csv(DEST/'national_annual_carriers.csv',index=False);pd.DataFrame(monthly).to_csv(DEST/'national_monthly_carriers.csv',index=False)
 save_json({'complete':True,'version':VERSION,'households':coverage,'native_monthly_max_error_ktoe':max(x['native_monthly_max_error_ktoe'] for x in checks),'solver_years':sum(x['solver_years'] for x in checks),'corners':['S13B13','S13B21','S21B21','S21B13'],'fixed_weather_year':2013,'fixed_appliance_year':2013},DEST/'manifest.json')
 print('COMPLETE',json.dumps(coverage),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['work','collect']);p.add_argument('--wave',type=int,choices=[2013,2021]);p.add_argument('--provinces',nargs='+');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
 work(a.wave,a.provinces,a.limit) if a.action=='work' else collect()
