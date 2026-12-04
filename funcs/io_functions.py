# -*- coding: utf-8 -*-
"""
Created on Tue Apr 30 12:34:51 2024

@author: vivijac14771
"""

import os
import io
import blosc
import pandas as pd
import numpy as np
import random
import pickle
import pvlib
# import pythermalcomfort.psychrometrics
from eureca_building.weather import WeatherFile
import time
import sys

from importlib import resources as impresources
from resources import HVAC_data as HVAC_data_file
from resources import user_data as user_data_file
from resources import appliances_data as appliances_data_file
from resources import conversion_factors as conversion_factors_file
from resources import weather_data as weather_data_file
from resources import envelope_data as envelope_data_file

from funcs.aux_functions import regioni
from funcs.datasets import survey_path
from funcs.era5_weather import epw_path, read_sites

def read_istat_data(year = 2013, selected_regions = None, number_of_buildings = None):
    
    tic = time.process_time()
    
    print("\nImporting ISTAT dataset..")
    istat_data = dict()
    
    istat_path = survey_path(year)
    
    istat_tot = pd.read_csv(istat_path, delimiter=';')
    if year == 2021:
        istat_tot["id"] = pd.to_numeric(istat_tot.ID_RECORD).astype(int)
        istat_tot["reg"] = pd.to_numeric(istat_tot.REGIO).astype(int) // 10
    istat_tot.index = istat_tot['id']  # edifici da 1 a 20000
    
    if not(selected_regions == None):
        ed_list = istat_tot.loc[istat_tot['reg'].isin(selected_regions)].index  #4,5,6
        istat_1 = istat_tot.loc[ed_list]    
        if not(number_of_buildings == None):
            ed_list_1 = select_subset(istat_1, number_of_buildings = number_of_buildings)
            istat = istat_1.loc[ed_list_1]
        else:
            ed_list_1 = 'all'
            istat = istat_1
    else:
        istat_1 = istat_tot
        if not(number_of_buildings == None):
            ed_list_1 = select_subset(istat_1, number_of_buildings = number_of_buildings)
            istat = istat_1.loc[ed_list_1]
        else:
            ed_list_1 = 'all'
            istat = istat_1
    # try:    
    #     istat = istat_1.drop('sample', axis=1)
    # except:
    #     istat = istat_1
        # print('No sample column to be removed')
        
    istat_data = {'year': year,
                  'istat_tot': istat_tot,
                  'istat': istat, 
                  'selected_buildings': ed_list_1
                  }
    
    comp_time = time.process_time() - tic
    print("[Import concluded in {:.2f} s]".format(comp_time))

    return istat_data


def select_subset(istat_df, number_of_buildings = None):
    ed_list = np.sort(random.sample(list(istat_df.id), number_of_buildings))
    return ed_list


def read_appliances_data(year = 2013):
    
    tic = time.process_time()
    
    print("\nImporting electrical appliances dataset..")
    
    # Import household appliances GfK
    # The 2021 adapter retains the audited 2013 efficiency and power parameters.
    parameter_year = 2013 if year == 2021 else year
    appliances_file = impresources.files(appliances_data_file) / f"Database_elettrodomestici_{parameter_year}.xlsx"
    
    # Lights
    db_lights = pd.read_excel(appliances_file,
                              sheet_name="illuminazioneMOIRAE", 
                              header=0,index_col=0)
    # Small household appliances
    db_little_appliances = pd.read_excel(appliances_file,
                                         sheet_name="piccoli_elettrodomestici_MOIRAE", 
                                         header=0,index_col=0)
    # Fridges and freezers
    db_refrigerators = pd.read_excel(appliances_file,
                                     sheet_name="frigoriferi", 
                                     header=0,index_col=0)
    # Big household appliances (washing machine, tumble dryers etc)
    db_appliances = pd.read_excel(appliances_file,
                                  sheet_name="grandi_elettrodomestici", 
                                  header=0,index_col=0)
    # TVs
    db_TVs = pd.read_excel(appliances_file,
                           sheet_name="schermi_MOIRAE", 
                           header=0,index_col=0)
    # Cooking devices 
    db_cookings = pd.read_excel(appliances_file,
                                sheet_name="cottura_cibi", 
                                header=0,index_col=0)
    # Cooling systems
    db_cool = pd.read_excel(appliances_file,
                            sheet_name="Raffrescamento", 
                            header=0, index_col=[0,1,2], usecols = "B,E:G")
    db_cool.sort_index(inplace = True)
    db_cool_cor = pd.read_excel(appliances_file,
                                sheet_name="CorrezioneRaffrescamento", 
                                header=0, index_col=[0,1], usecols = "A,C,E")
    db_cool_cor.sort_index(inplace = True)
    
    # Standby 
    db_standby = pd.read_excel(appliances_file,
                               sheet_name="Standby", 
                               header=0)
    # DHW 
    db_dhw = pd.read_excel(appliances_file,
                           sheet_name="ACS", 
                           header=0,index_col=0)
    
    appliances_data = {'year': year,
                       'db_lights': db_lights, 
                       'db_little_appliances': db_little_appliances,
                       'db_refrigerators': db_refrigerators,
                       'db_appliances': db_appliances,
                       'db_TVs': db_TVs,
                       'db_cookings': db_cookings,
                       'db_cool': db_cool,
                       'db_cool_cor': db_cool_cor,
                       'db_standby': db_standby,
                       'db_dhw': db_dhw
                       }  
    
    comp_time = time.process_time() - tic
    print("[Import concluded in {:.2f} s]".format(comp_time))
    
    return appliances_data



def read_weather_data(year = 'CTI', replace_data = True, month_resample = True, *, era5_dir=None, **kwargs):
    if era5_dir is not None:
        return read_era5_weather(era5_dir, year, month_resample)
    from resources.weather_data import CTI as weather_data_classes
    
    # irradiances_calculation = kwargs['irradiances_calculation']
    
    tic = time.process_time()
    
    print("\nImporting weather data..")
    
    if replace_data == True:
        weather_file = 'WeatherData_' + str(year) + '.pickle'
    else:
        weather_file = 'WeatherData_CTI.pickle'

    cti_file = impresources.files(weather_data_file) / weather_file

    # read weather data
    w = pd.read_pickle(cti_file)
    
    # ----------------------------------------------------------------------
    #                         to be replaced
    print('Reading weather file classes from CTI reference year')

    w_eureca = dict()
    for reg in regioni.values():

        cti_file = impresources.files(weather_data_classes) / (f'WeatherData_CTI_eureca_classes_{reg}.dat')
        with open(cti_file, 'rb') as handle:
            w_eureca_cp = handle.read()
        w_eureca.update(pickle.loads(blosc.decompress(w_eureca_cp)))


    # ----------------------------------------------------------------------
    #                            new code
    if replace_data == True:
        # irradiances_calculation = True
        w_eureca = replace_eureca_weather_classes(w,
                                                  w_eureca,
                                                  irradiances_calculation = True)
    
    # ----------------------------------------------------------------------
        
    print('Reading template weather file from CTI reference year')
    weather_data = dict()
    weather_data['hourly'] = w
    weather_data['eureca_class'] = w_eureca
    if month_resample == True:
        w_resampled = resample_weather_data(w)
        weather_data['monthly'] = w_resampled
        
    comp_time = time.process_time() - tic
    print("[Import concluded in {:.2f} s]".format(comp_time))
         
    return weather_data


def read_era5_weather(directory, year, month_resample=True, *, regions=None, province_sites=None,
                     prepared_classes=False):
    """Load province-keyed EPWs or archived weather classes."""
    if prepared_classes and month_resample:
        raise ValueError("Prepared weather classes are available for hourly simulations")
    sites = read_sites()
    provinces = {site["region"]: site["province"] for site in sites}
    if len(sites) != len(provinces) or set(provinces) != set(regioni.values()):
        raise ValueError("The ERA5 pilot requires exactly one site per model region")
    if regions is not None:
        provinces = {name: provinces[name] for name in regions}
    weather_provinces = (provinces.values() if province_sites is None else
                         (site["province"] for site in read_sites(province_sites)
                          if regions is None or site["region"] in regions))
    paths = {province: directory / str(year) / f"{province}.pickle" if prepared_classes
             else epw_path(directory, year, province) for province in weather_provinces}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing weather files: " + ", ".join(missing))
    hourly, eureca = {}, {}
    for province, path in paths.items():
        if prepared_classes:
            with path.open("rb") as stream:
                eureca[province] = pickle.load(stream)
            continue
        # Preserve the historical weather values in the model's existing 365-day calendar.
        epw, _ = pvlib.iotools.read_epw(str(path), coerce_year=2023)
        if len(epw) != 8760 or not epw.index.is_unique:
            raise ValueError(f"{path} must contain 8760 unique hours")
        hourly[province] = epw[["month", "temp_air", "relative_humidity", "ghi", "wind_speed"]].rename(
            columns={"temp_air": "air_temp", "relative_humidity": "rel_hum", "ghi": "sol_ghi",
                     "wind_speed": "wind_vel"}
        )
        eureca[province] = WeatherFile(str(path), year=2023, time_steps=1,
                                       azimuth_subdivisions=8, height_subdivisions=4)
    result = {"hourly": hourly, "eureca_class": eureca, "province_by_region": provinces}
    if month_resample:
        result["monthly"] = resample_weather_data(hourly)
    return result


def resample_weather_data(weather_df):
    provs = list(weather_df.keys())
    w = dict()
    w_vars = ['air_temp','rel_hum','sol_ghi','wind_vel']
    for prov in provs: 
        w[prov] = pd.DataFrame(columns=w_vars)
        for var in w_vars:
            w[prov][var] = weather_df[prov].groupby('month')[var].mean()
    return w
  
      
def read_envelopes_data(selected_buildings = None):
    
    tic = time.process_time()
    
    print("\nImporting building envelopes information (already processed)..")
    # Import building envelopes

    # envelope_file = 'envelopes.pickle'
    # envelope_path = os.path.join(main_wd, 'resources', 'envelope_data',
    #                              envelope_file)
    # selected_envelopes = dict()
    # with open(envelope_path, 'rb') as handle:
    #     envelopes = pickle.load(handle)

    envelopes = dict()
    for sec in range(1,6):

        env_file = impresources.files(envelope_data_file) / (f'envelopes_{sec}.pickle')
        with open(env_file, 'rb') as handle:
            env_classes = pickle.load(handle)
        envelopes.update(env_classes)

    selected_envelopes = dict()
    if selected_buildings is None:
        selected_envelopes = envelopes
    else:
        # selected_envelopes = [envelopes[s] for s in selected_buildings]
        for s in selected_buildings:
            selected_envelopes.update({s: envelopes[s]})
            
    comp_time = time.process_time() - tic
    print("[Import concluded in {:.2f} s]".format(comp_time))
    
    return selected_envelopes


def save_output(output_path, res):
    tic = time.process_time()   
    print("\nSaving simulation results into output file..")
    time_string = time.strftime("%Y-%m-%d_%H-%M-%S", time.gmtime())
    output_file = 'output_' + time_string + '.pickle'
    if not os.path.isdir(os.path.join(output_path, 'output')):
        os.mkdir(os.path.join(output_path, 'output'))
    output_path = os.path.join(output_path, 'output', output_file)
    output = dict()
    # output['consumption_appliances'] = consumption_appliances
    # output['consumption_hvac'] = consumption_hvac
    # output['buildings_data'] = buildings_data
    output['res'] = res

    with open(output_path, 'wb') as handle:
        pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)
    comp_time = time.process_time() - tic
    print("[Results successfully saved in {:.2f} s]".format(comp_time))
    return

def import_output(filename):
    main_wd = sys.path[0]
    results_path = os.path.join(main_wd, 'output', filename)
    with open(results_path, 'rb') as handle:
        output = pickle.load(handle)
    # consumption_appliances = output['consumption_appliances']
    # consumption_hvac = output['consumption_hvac']
    # buildings_data = output['buildings_data']
    res = output['res']
    return res #consumption_appliances, consumption_hvac, buildings_data

def weather_template_import(filename):
    # weather_path = os.path.join(main_wd, 'resources', 'weather_data', filename)
    # with open(filename, 'rb') as handle:
    #     w = pickle.load(handle)
    w = pd.read_pickle(filename)
    
    return w

def replace_eureca_weather_classes(w, w_eureca, irradiances_calculation = True):
    
    # path to template epw file (to be changed according to region)
    # epw_template_file = os.path.join(main_wd, 'resources', 'weather_data', 
    #                                  'epw_template_files', 'ITA_Rome.162420_IWEC.epw')
    w_eureca_new = w_eureca
    provs = list(w.keys())
    # w_vars = ['air_temp','rel_hum','sol_ghi','wind_vel']
    for prov in provs:  
        # epw_template_file = w_eureca[prov]
        # w_eureca_new[prov] = WeatherFile(epw = epw_template_file, 
        #                              year=None, 
        #                              time_steps= 1, 
        #                              irradiances_calculation= True, 
        #                              azimuth_subdivisions = 8, 
        #                              height_subdivisions = 3, 
        #                              urban_shading_tol=[80., 100., 80.], 
        #                              new_weather_data = w[prov])
        # w_class = w_eureca[prov]
        w_eureca_new[prov].replace_weather_data(irradiances_calculation = irradiances_calculation, 
                                                new_weather_data = w[prov])
    
    return w_eureca_new



