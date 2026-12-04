"""Native 1C hourly solver including the stock model's humidity accounting.

Geometry and ISO solar gains are prepared by EUReCA. This module repeats its
hourly balance for every weather year, without annual correction factors.
"""
import numpy as np
from scipy import interpolate
from numba import njit
from funcs.sensible_1c import _fixed_load, _temperature_setpoint, _design_cooling


def weather_prepared(base, zone, weather):
    """Recompute the native ISO hourly solar forcing without monthly reporting.

    This is the same surface calculation as calculate_zone_loads_ISO13790.
    The geometry/network constants do not depend on the weather year.
    """
    glass_total = 0.
    opaque_total = 0.
    for surface in zone._surface_list:
        if surface.surface_type not in ("ExtWall", "Roof"):
            continue
        shade = surface.shading_coefficient if hasattr(surface, "shading_coefficient") else 1.
        radiation = weather.hourly_data_irradiances[float(surface._azimuth_round)][float(surface._height_round)]
        direct, total = radiation["direct"], radiation["global"]
        if hasattr(surface, "window"):
            window = surface.window
            shgc = interpolate.splev(radiation["AOI"], window.solar_heat_gain_coef_profile, der=0)
            diffuse = interpolate.splev(70, window.solar_heat_gain_coef_profile, der=0)
            glass_total += (shade*direct*window._shading_coef_ext*window._shading_coef_int*(1-window._frame_factor)*shgc*surface._glazed_area
                            + (total-direct)*window._shading_coef_ext*window._shading_coef_int*(1-window._frame_factor)*diffuse*surface._glazed_area)
        opaque_total += (shade*total*surface._construction.ext_absorptance*surface._construction._R_se*surface._construction._u_value_net*surface._opaque_area
                         - surface._sky_view_factor*surface._construction._R_se*surface._construction._u_value_net*surface._opaque_area
                         *surface.get_surface_external_radiative_coefficient()*weather.general_data["average_dt_air_sky"])
    return (weather.hourly_data["out_air_db_temperature"], base[1], base[2], glass_total+opaque_total, *base[4:])


@njit(cache=True)
def annual_native(ext, infiltration, phi_ia, phi_st, phi_m, heat, cool,
                  specific_humidity, pressure, volume, time_start, time_stop, warmup,
                  is_, win, ms, em, air_capacity, mass_capacity,
                  heat_sigma, cool_sigma, pmax, pmin, time_step):
    mass = mass_capacity + em + ms
    surface = is_ + win + ms - ms * ms / mass
    ta, tm, humidity = 15., 15., .0105
    loads = np.empty(time_stop - time_start)
    latent = np.empty(time_stop - time_start)
    rho_air, air_cp, latent_heat, vapour_cp = 1.2, 1000., 2501000., 1875.
    storage = rho_air * volume / time_step
    for t in range(time_start - warmup, time_stop):
        e, inf = ext[t], infiltration[t]
        air = is_ + inf + air_capacity
        fixed0 = -inf * e - phi_ia[t] - air_capacity * ta
        fixed2 = -em * e - phi_m[t] - mass_capacity * tm
        new_ta, new_tm = _fixed_load(fixed0, -.5 * phi_st[t] - win * e,
                                     fixed2, is_, ms, mass, surface, air)
        power = 0.
        if new_ta < heat[t]:
            ts = heat[t]
            power, new_tm = _temperature_setpoint(
                inf * (ts-e) - phi_ia[t] + is_ * ts + air_capacity * (ts-ta),
                -is_ * ts - phi_st[t] - win * e, fixed2, is_, ms, mass, surface,
                heat_sigma[0], heat_sigma[1])
            new_ta = ts
            if power > pmax:
                power = pmax
                new_ta, new_tm = _fixed_load(
                    fixed0 - power * heat_sigma[1], -phi_st[t] * heat_sigma[0] - win * e,
                    fixed2, is_, ms, mass, surface, air)
        if new_ta > cool[t]:
            ts = cool[t]
            power, new_tm = _temperature_setpoint(
                inf * (ts-e) - phi_ia[t] + is_ * ts + air_capacity * (ts-ta),
                -is_ * ts - phi_st[t] - win * e, fixed2, is_, ms, mass, surface,
                cool_sigma[0], cool_sigma[1])
            new_ta = ts
            if power < pmin:
                power = pmin
                new_ta, new_tm = _fixed_load(
                    fixed0 - power * cool_sigma[1], -phi_st[t] * cool_sigma[0] - win * e,
                    fixed2, is_, ms, mass, surface, air)
        flow = inf / air_cp
        unconditioned = (flow*specific_humidity[t] + storage*humidity)/(flow+storage)
        saturated = 610.5 * np.exp((21.875*new_ta)/(265.5+new_ta)) if new_ta < 0 else 610.5*np.exp((17.269*new_ta)/(237.3+new_ta))
        rh = pressure[t] * unconditioned / (0.622+unconditioned) / saturated
        latent_power = 0.
        new_humidity = unconditioned
        if rh < 0 or rh > 1:
            target = 0. if rh < 0 else .622*saturated/(pressure[t]-saturated)
            latent_power = -(flow*(specific_humidity[t]-target) - storage*(target-humidity))*(latent_heat+vapour_cp*new_ta)
            new_humidity = target
        ta, tm, humidity = new_ta, new_tm, new_humidity
        if t >= time_start:
            loads[t-time_start], latent[t-time_start] = power, latent_power
    return loads, latent


def replay_native(prepared, usage, weather, config, volume):
    (ext, inf_rate, air_cp, solar, mass_fraction, surface_fraction, constants,
     heat_sigma, cool_sigma, design_sigma, design_ua) = prepared
    people = usage["people"] * (usage["n_px"] * (110*.55))
    appliance = usage["appliances"]
    phi_ia = .7*people + (.99*.8)*appliance
    radiant = .3*people + (.99*.2)*appliance + solar
    phi_st, phi_m = surface_fraction*radiant, mass_fraction*radiant
    heat, cool = usage["schedule_set_heating"], usage["schedule_set_cooling"]
    inf = inf_rate*np.where((ext > 24.) & (cool > 30.), 5., .3)*air_cp
    difference = 20. - (ext.min()-15.)
    pmax = design_ua*difference + inf.max()*difference
    pmin = _design_cooling(ext, inf, phi_ia, phi_st, phi_m, cool.min(), 24*config.ts_per_hour,
                           *constants, design_sigma)
    return annual_native(ext, inf, phi_ia, phi_st, phi_m, heat, cool,
                         weather.hourly_data["out_air_specific_humidity"],
                         weather.hourly_data["out_air_pressure"], volume,
                         config.start_time_step, config.final_time_step, 100*config.ts_per_hour,
                         *constants, heat_sigma, cool_sigma, pmax, pmin, config.time_step)
