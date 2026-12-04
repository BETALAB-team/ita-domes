"""Auditable EIA efficiency sensitivity, independent of observed energy balances."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np

@lru_cache(maxsize=1)
def parameters():
 return json.loads((Path(__file__).resolve().parents[1]/'resources/HVAC_data/system_efficiency_eia_2024.json').read_text())

def technology(row,wave,fuel,service,aux=False):
 if fuel in ('None','DH','UnknownCentral','Unknown','Solar'):return 'unchanged'
 if service=='cool':
  kind=row.get('q_5_0' if wave==2013 else ('v5_8_new' if aux else 'v5_0'))
  return 'cool_portable' if kind in ([4,6] if wave==2013 else [3,5]) else 'cool_fixed'
 if fuel=='Electric':
  if wave==2013:
   hp=row.get('q_4_3' if service=='water' else 'q_3_2')==1
   kind=row.get('q_4_4' if service=='water' else 'q_3_3')
   hp=hp and kind in (1,2,4,9)
  else:
   name=('v4_12_new' if aux else 'v4_0') if service=='water' else ('v3_10_new' if aux else 'v3_0')
   kind=row.get(name);hp=kind in ([3] if service=='water' else [3,9])
   if not aux:hp=hp or row.get('v4_8_new' if service=='water' else 'v3_2')==1
  if service=='water':return 'hp_water' if hp else 'electric_water'
  if not hp:return 'unchanged'
  air=(kind in (1,9)) if wave==2013 else kind in (3,9)
  return 'air_hp' if air else 'hydronic_hp'
 if fuel in ('NaturalGas','LPG'):
  if service=='water':return 'gas_combi_water' if row.get('q_4_1' if wave==2013 else 'v2_8')==1 else 'gas_water'
  return 'gas_heat'
 if fuel in ('Gasoline','Kerosene'):return 'oil_water' if service=='water' else 'oil_heat'
 if fuel=='Biomass':
  if service=='water':return 'unchanged'
  kind=row.get('q_3_0' if wave==2013 else ('v3_10_new' if aux else 'v3_0'))
  if (wave==2021 and kind==6) or (wave==2013 and kind==3 and row.get('q_2_32D')==1 and row.get('q_2_32C')!=1):return 'open_fireplace'
  pellet=row.get('q_6_13_ric',0)>0 if wave==2013 else row.get('v6_1b')==1 and row.get('v6_1a')!=1
  return ('pellet_' if pellet else 'wood_')+('boiler' if kind in (1,2) else 'stove')
 return 'unchanged'

def equipment_age(row,wave,service,aux=False):
 if aux:return None
 if wave==2021:
  field={'heat':'v3_5_mfr','water':'v4_10_mfr','cool':'v5_4_mfr'}[service]
  return {1:1.5,2:3.5,3:5.5,4:8.5,5:13.,6:17.5,7:25.}.get(row.get(field))
 if service=='cool':return {0:0.,1:0.,2:1.,3:2.,4:4.,5:8.,6:12.,7:12.}.get(row.get('q_5_4_ric'))
 return None

def conversion_ratio(row,wave,fuel,service,*,year=2021,aux=False,generation=None,curve=None):
 p=parameters();key=curve or technology(row,wave,fuel,service,aux)
 age=equipment_age(row,wave,service,aux)
 uses_age=service=='cool' and not aux or (wave==2021 and fuel in ('NaturalGas','LPG','Gasoline','Kerosene') and not aux)
 method='sales_cohort' if key!='unchanged' and uses_age and age is not None else 'stock'
 table=p['sales' if method=='sales_cohort' else 'stock'][key]
 old=2013-age if method=='sales_cohort' else 2013
 new=year-age if method=='sales_cohort' else year
 if key=='unchanged':a=b=1.;outside=False
 else:
  a=float(np.interp(old,table['years'],table['values']));b=float(np.interp(new,table['years'],table['values']))
  outside=old<min(table['years']) or new>max(table['years'])
 ratio=a/b;uncapped=ratio
 # A fixed-load electric resistance conversion cannot exceed unity. Fossil and
 # biomass conversion retain the native generation basis and a physical bound.
 bounded=key in ('gas_heat','oil_heat','gas_combi_water','gas_water','oil_water','electric_water','wood_boiler','pellet_boiler','wood_stove','pellet_stove','open_fireplace')
 if bounded and generation is not None and generation>0:ratio=max(ratio,generation/max(1.,generation))
 return float(ratio),{'curve':key,'method':method,'age_years':age,'source_reference_year':old,'source_scenario_year':new,
  'source_reference_value':a,'source_scenario_value':b,'uncapped_input_ratio':uncapped,'input_ratio':float(ratio),'generation_bound_applied':ratio>uncapped+1e-12,
  'source_endpoint_used':bool(outside),'pdf_page':table.get('pdf_page'),'native_generation':generation}
