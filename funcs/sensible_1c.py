"""Accelerate the EUReCA 1C sensible balance for unventilated ita-domes zones."""

from numba import njit
import numpy as np


@njit(cache=True)
def _fixed_load(q0, q1, q2, is_, ms, mass, surface, air):
    surface_rhs = q1 + ms * q2 / mass
    ta = -(q0 + is_ * surface_rhs / surface) / (air - is_ * is_ / surface)
    ts = (is_ * ta - surface_rhs) / surface
    return ta, (ms * ts - q2) / mass


@njit(cache=True)
def _temperature_setpoint(q0, q1, q2, is_, ms, mass, surface, radiant, convective):
    surface_rhs = q1 + ms * q2 / mass
    power = (q0 + is_ * surface_rhs / surface) / (convective + is_ * radiant / surface)
    ts = (radiant * power - surface_rhs) / surface
    return power, (ms * ts - q2) / mass


@njit(cache=True)
def _annual(ext, infiltration, phi_ia, phi_st, phi_m, heat, cool, time_start, time_stop, warmup,
            is_, win, ms, em, air_capacity, mass_capacity, heat_sigma, cool_sigma, pmax, pmin):
    # Eliminate the surface and mass nodes in the same 3x3 systems as
    # ThermalZone.sensible_balance_1C, preserving the legacy fixed-load RHS.
    mass = mass_capacity + em + ms
    surface = is_ + win + ms - ms * ms / mass
    ta, tm = 15., 15.
    loads = np.empty(time_stop - time_start)
    for t in range(time_start - warmup, time_stop):
        e, inf = ext[t], infiltration[t]
        air = is_ + inf + air_capacity
        fixed0 = -inf * e - phi_ia[t] - air_capacity * ta
        fixed2 = -em * e - phi_m[t] - mass_capacity * tm
        new_ta, new_tm = _fixed_load(fixed0, -.5 * phi_st[t] - win * e, fixed2,
                                     is_, ms, mass, surface, air)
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
        ta, tm = new_ta, new_tm
        if t >= time_start:
            loads[t-time_start] = power
    return loads


def annual_zone_load(zone, weather, config, air_specific_heat):
    if zone.natural_ventilation is not None or np.any(zone.air_handling_unit.air_flow_rate_kg_S):
        raise ValueError("The sensible-only 1C path requires zero natural and mechanical ventilation")
    return _annual(
        weather.hourly_data["out_air_db_temperature"], zone.infiltration_air_flow_rate * air_specific_heat,
        zone.phi_ia, zone.phi_st, zone.phi_m, zone._temperature_setpoint.schedule_lower.schedule,
        zone._temperature_setpoint.schedule_upper.schedule, config.start_time_step, config.final_time_step,
        100 * config.ts_per_hour, zone.Htr_is, zone.Htr_w, zone.Htr_ms, zone.Htr_em,
        zone._air_thermal_capacity / config.time_step, zone.Cm / config.time_step,
        np.asarray(zone.heating_sigma["1C"], dtype=float), np.asarray(zone.cooling_sigma["1C"], dtype=float),
        zone.design_heating_system_power, zone.design_sensible_cooling_system_power)


@njit(cache=True)
def _design_cooling(ext, inf, phi_ia, phi_st, phi_m, target, radius,
                    is_, win, ms, em, air_capacity, mass_capacity, sigma):
    mass = mass_capacity + em + ms
    surface = is_ + win + ms - ms * ms / mass
    center = ext.argmax()
    pmin = 0.
    for t in range(center-radius, center+radius):
        e = ext[t]
        power, _ = _temperature_setpoint(
            inf[t] * (target-e) - phi_ia[t] + is_ * target + air_capacity * (target-27.),
            -is_ * target - phi_st[t] - win * e, -em * e - phi_m[t] - mass_capacity * 27.,
            is_, ms, mass, surface, sigma[0], sigma[1])
        pmin = min(pmin, power)
    return 1.2 * pmin


def prepare_zone(zone, weather, config, air_specific_heat, default_cooling_sigma):
    """Capture fixed geometry and weather terms from the native EUReCA setup."""
    mass_fraction = zone.Am / zone.Atot
    if mass_fraction <= 0:
        raise ValueError("A positive mass fraction is required to recover the solar forcing")
    return (
        weather.hourly_data["out_air_db_temperature"],
        zone.infiltration_list[0].nominal_value_absolute, air_specific_heat,
        zone.phi_m / mass_fraction - zone.radiative_load,
        mass_fraction, 1 - mass_fraction - zone.Htr_w / (9.1 * zone.Atot),
        (zone.Htr_is, zone.Htr_w, zone.Htr_ms, zone.Htr_em,
         zone._air_thermal_capacity / config.time_step, zone.Cm / config.time_step),
        np.asarray(zone.heating_sigma["1C"], dtype=float), np.asarray(zone.cooling_sigma["1C"], dtype=float),
        np.asarray(default_cooling_sigma, dtype=float), 1.3 * (zone.Htr_op + zone.Htr_w))


def replay_zone(prepared, usage, config):
    (ext, inf_rate, air_cp, solar, mass_fraction, surface_fraction, constants,
     heat_sigma, cool_sigma, design_sigma, design_ua) = prepared
    people = usage["people"] * (usage["n_px"] * (110 * .55))
    appliance = usage["appliances"]
    phi_ia = .7 * people + (.99 * .8) * appliance
    radiant = .3 * people + (.99 * .2) * appliance + solar
    phi_st, phi_m = surface_fraction * radiant, mass_fraction * radiant
    heat, cool = usage["schedule_set_heating"], usage["schedule_set_cooling"]
    # The native setup opens windows when it is warm and cooling is off.
    inf = (inf_rate * np.where((ext > 24.) & (cool > 30.), 5., .3)) * air_cp
    delta = 20. - (ext.min() - 15.)
    pmax = design_ua * delta + inf.max() * delta
    pmin = _design_cooling(ext, inf, phi_ia, phi_st, phi_m, cool.min(), 24 * config.ts_per_hour,
                           *constants, design_sigma)
    return _annual(ext, inf, phi_ia, phi_st, phi_m, heat, cool, config.start_time_step,
                   config.final_time_step, 100 * config.ts_per_hour, *constants,
                   heat_sigma, cool_sigma, pmax, pmin)
