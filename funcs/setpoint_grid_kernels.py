"""Exact batched 1C setpoint experiments with native equipment capacity.

This module leaves hourly_grid_kernels.py unchanged. Each policy keeps its own
air, mass and humidity state through all 8760 hours. Native operators and solar
forcing are shared; target-dependent forcing is affine, not demand interpolation.

Heating offsets shift every positive native programme value, including setbacks.
The native 0 degree OFF sentinel stays 0. Cooling offsets shift active targets
below 30 degrees; the native 40 degree OFF sentinel stays 40. The caller keeps
the original operating schedules, cooling-room partitions and fuel-allocation
weights. A separate call is needed for each distinct native schedule/room split.
"""
import numpy as np
from numba import njit, prange
from funcs.hourly_grid_kernels import operators, MONTH_INDEX, SAT_PRESSURE
from funcs.sensible_1c import _temperature_setpoint


@njit(cache=True, parallel=True)
def _sweep_setpoints(prepared, people, profile, heat, cool, gains, capacity_gains,
                     heat_offsets, cool_offsets, weights, humidity, pressure,
                     volume, start, stop, warmup, time_step, native_humidity):
    state, cap, base, gain, infiltration, flags, pmax = operators(prepared, people, profile, heat, cool)
    ext, rate, cp, solar, mf, sf, constants, hs, cs, ds, ua = prepared
    is_, win, ms, em, ac, mc = constants
    mass = mc + em + ms
    surface = is_ + win + ms - ms * ms / mass
    # Derivatives of the set-temperature equations, for the two native airflow
    # modes. All matrices are unchanged by a target shift below the 30C gate.
    target_response = np.empty((2, 2, 2))
    for flag in range(2):
        inf = rate * (5. if flag else .3) * cp
        for mode, sigma in ((0, hs), (1, cs)):
            target_response[mode, flag, :] = _temperature_setpoint(
                inf + is_ + ac, -is_, 0., is_, ms, mass, surface, sigma[0], sigma[1])
    output = np.zeros((len(gains), 12, weights.shape[1] + 1))
    # Hours and degree-hours with an unmet native heating/cooling programme.
    diagnostics = np.zeros((len(gains), 4))
    native_cooling_design_target = cool.min()
    design_center = ext.argmax()
    # Repeated temperature policies normally share one or two design-gain
    # values. Compute their native cooling capacities once, outside the parfor.
    pmins = np.empty(len(gains))
    for i in range(len(gains)):
        duplicate = -1
        for j in range(i):
            if capacity_gains[j] == capacity_gains[i]:
                duplicate = j
                break
        if duplicate >= 0:
            pmins[i] = pmins[duplicate]
            continue
        # Keep the native design target. Recomputing this from a shifted target
        # would change cooling equipment capacity during a thermostat experiment.
        # This is _design_cooling's exact 48-hour equation, evaluated at the
        # required points instead of allocating three full-year arrays per gain.
        design_minimum = 0.
        for t in range(design_center - 24, design_center + 24):
            e = ext[t]
            appliance = profile[t] * capacity_gains[i]
            ia = .7 * people[t] + (.99 * .8) * appliance
            rad = .3 * people[t] + (.99 * .2) * appliance + solar[t]
            target = native_cooling_design_target
            power, _ = _temperature_setpoint(
                infiltration[t] * (target - e) - ia + is_ * target + ac * (target - 27.),
                -is_ * target - sf * rad - win * e,
                -em * e - mf * rad - mc * 27.,
                is_, ms, mass, surface, ds[0], ds[1])
            design_minimum = min(design_minimum, power)
        pmins[i] = 1.2 * design_minimum
    for i in prange(len(gains)):
        scalar = gains[i]
        pmin = pmins[i]
        delta_h, delta_c = heat_offsets[i], cool_offsets[i]
        ta, tm, water = 15., 15., .0105
        storage = 1.2 * volume / time_step
        for t in range(start - warmup, stop):
            flag = flags[t]
            heat_delta = delta_h if heat[t] > 0. else 0.
            cool_delta = delta_c if cool[t] < 30. else 0.
            target_heat, target_cool = heat[t] + heat_delta, cool[t] + cool_delta
            new_ta = state[0, flag, 0, 0] * ta + state[0, flag, 0, 1] * tm + base[0, 0, t] + gain[0, 0, t] * scalar
            new_tm = state[0, flag, 1, 0] * ta + state[0, flag, 1, 1] * tm + base[0, 1, t] + gain[0, 1, t] * scalar
            power = 0.
            if new_ta < target_heat:
                power = (state[1, flag, 0, 0] * ta + state[1, flag, 0, 1] * tm + base[1, 0, t]
                         + gain[1, 0, t] * scalar + target_response[0, flag, 0] * heat_delta)
                new_tm = (state[1, flag, 1, 0] * ta + state[1, flag, 1, 1] * tm + base[1, 1, t]
                          + gain[1, 1, t] * scalar + target_response[0, flag, 1] * heat_delta)
                new_ta = target_heat
                if power > pmax:
                    power = pmax
                    new_ta = state[0, flag, 0, 0] * ta + state[0, flag, 0, 1] * tm + base[3, 0, t] + gain[3, 0, t] * scalar + cap[0, flag, 0] * power
                    new_tm = state[0, flag, 1, 0] * ta + state[0, flag, 1, 1] * tm + base[3, 1, t] + gain[3, 1, t] * scalar + cap[0, flag, 1] * power
            if new_ta > target_cool:
                power = (state[2, flag, 0, 0] * ta + state[2, flag, 0, 1] * tm + base[2, 0, t]
                         + gain[2, 0, t] * scalar + target_response[1, flag, 0] * cool_delta)
                new_tm = (state[2, flag, 1, 0] * ta + state[2, flag, 1, 1] * tm + base[2, 1, t]
                          + gain[2, 1, t] * scalar + target_response[1, flag, 1] * cool_delta)
                new_ta = target_cool
                if power < pmin:
                    power = pmin
                    new_ta = state[0, flag, 0, 0] * ta + state[0, flag, 0, 1] * tm + base[4, 0, t] + gain[4, 0, t] * scalar + cap[1, flag, 0] * power
                    new_tm = state[0, flag, 1, 0] * ta + state[0, flag, 1, 1] * tm + base[4, 1, t] + gain[4, 1, t] * scalar + cap[1, flag, 1] * power
            latent = 0.
            if native_humidity:
                flow = infiltration[t] / 1000.
                previous_water = water
                unconditioned = (flow * humidity[t] + storage * previous_water) / (flow + storage)
                vapour = pressure[t] * unconditioned / (.622 + unconditioned)
                floor = int(np.floor(new_ta))
                safe = unconditioned >= 0. and floor >= -80 and floor <= 100
                if safe:
                    safe = vapour < SAT_PRESSURE[floor + 80] * (1 - 1e-12)
                water = unconditioned
                if not safe:
                    sat = 610.5 * np.exp(21.875 * new_ta / (265.5 + new_ta)) if new_ta < 0. else 610.5 * np.exp(17.269 * new_ta / (237.3 + new_ta))
                    rh = vapour / sat
                    if rh < 0. or rh > 1.:
                        target = 0. if rh < 0. else .622 * sat / (pressure[t] - sat)
                        latent = -(flow * (humidity[t] - target) - storage * (target - previous_water)) * (2501000. + 1875. * new_ta)
                        water = target
            ta, tm = new_ta, new_tm
            if t >= start:
                month = MONTH_INDEX[t - start]
                positive = max(power, 0.)
                output[i, month, 0] += positive * weights[t, 0]
                output[i, month, 1] += positive * weights[t, 1]
                output[i, month, 2] += (positive * weights[t, 2] if native_humidity else max(-power, 0.) * weights[t, 2])
                output[i, month, 3] += 2 * max(latent, 0.)
                if weights.shape[1] == 4 and not native_humidity:
                    output[i, month, 4] += max(-power, 0.) * weights[t, 3]
                if heat[t] > 0. and new_ta < target_heat - 1e-9:
                    diagnostics[i, 0] += time_step / 3600.
                    diagnostics[i, 1] += (target_heat - new_ta) * time_step / 3600.
                if cool[t] < 30. and new_ta > target_cool + 1e-9:
                    diagnostics[i, 2] += time_step / 3600.
                    diagnostics[i, 3] += (new_ta - target_cool) * time_step / 3600.
    return output, diagnostics


def sweep_setpoints(prepared, people, profile, heat, cool, gains, weights,
                    humidity, pressure, volume, heat_offsets, cool_offsets, *,
                    start=0, stop=8760, warmup=100, time_step=3600.,
                    native_humidity=False, capacity_gains=None,
                    return_diagnostics=False):
    """Return candidate x month x native balances (four or five channels).

    ``gains`` is annual appliance/internal-gain Wh, as in GridExperiment.call;
    people is the existing hourly sensible people load and profile sums to one.
    gains/heat_offsets/cool_offsets broadcast to one candidate dimension. weights
    has the existing 8760 x 3 service-allocation shape and is shared by policies.
    Native humidity channels: main sensible heat, weighted secondary heat1/2,
    twice positive latent. Sensible channels: weighted main/aux heat, cooling
    electric input, zero latent. Thus all existing carrier-conversion code works.
    Optional weights[8760,4] adds the portable-auxiliary fraction of native
    cooling-electric input in column3. The result then has a fifth channel with
    that portable-auxiliary input; the original first four are unchanged. Its
    split is zero for native_humidity=True. Thermal states are not duplicated.

    ``capacity_gains`` defaults to gains. Supply the stock's unchanged design
    gains explicitly if candidates also change gains and capacity must stay fixed
    across that change. The design target always remains native cool.min().

    Optional diagnostics are candidate x [heating unmet hours, heating degree-h,
    cooling unmet hours, cooling degree-h]. No hourly household arrays are saved.
    """
    gains, dh, dc = np.broadcast_arrays(np.asarray(gains, float),
                                        np.asarray(heat_offsets, float),
                                        np.asarray(cool_offsets, float))
    if gains.ndim > 1:
        raise ValueError('Flatten policy/gain combinations into one candidate axis')
    gains, dh, dc = [np.ascontiguousarray(x.reshape(-1)) for x in [gains, dh, dc]]
    if not len(gains) or not all(np.isfinite(x).all() for x in [gains, dh, dc]) or (gains < 0).any():
        raise ValueError('Finite, nonnegative gains and finite nonempty policy arrays are required')
    design = gains if capacity_gains is None else np.ascontiguousarray(np.broadcast_to(np.asarray(capacity_gains, float), gains.shape))
    if not np.isfinite(design).all() or (design < 0).any():
        raise ValueError('Design gains must be finite and nonnegative')
    heat, cool, people, profile, humidity, pressure = [np.ascontiguousarray(np.asarray(x, float)) for x in [heat, cool, people, profile, humidity, pressure]]
    weights = np.ascontiguousarray(np.asarray(weights, float))
    if any(x.shape != (8760,) for x in [heat, cool, people, profile, humidity, pressure]) or weights.shape not in ((8760, 3), (8760, 4)):
        raise ValueError('This kernel requires 8760-hour profiles and weights[8760,3 or4]')
    if weights.shape[1] == 4 and not native_humidity and (weights[:,3] > weights[:,2] + 1e-12).any():
        raise ValueError('Portable auxiliary cooling weight exceeds total cooling weight')
    if start != 0 or stop != 8760 or warmup < 0 or warmup > 8760 or time_step != 3600.:
        raise ValueError('Use the native whole non-leap year at one-hour steps')
    active_heat, active_cool = heat > 0., cool < 30.
    for h, c in zip(dh, dc):
        shifted_h = heat + active_heat * h
        shifted_c = cool + active_cool * c
        if (shifted_c[active_cool] >= 30.).any():
            raise ValueError('Active cooling targets must stay below the native 30C ventilation gate')
        if (shifted_h[active_heat] <= 0.).any():
            raise ValueError('Positive heating programme targets must remain positive')
        if (shifted_h > shifted_c + 1e-10).any():
            raise ValueError('A policy crosses simultaneous heating and cooling targets')
    result, diagnostics = _sweep_setpoints(prepared, people, profile, heat, cool,
        gains, design, dh, dc, weights, humidity, pressure, float(volume),
        int(start), int(stop), int(warmup), float(time_step), bool(native_humidity))
    if not np.isfinite(result).all() or not np.isfinite(diagnostics).all():
        raise ValueError('The setpoint balance produced a nonfinite result')
    return (result, diagnostics) if return_diagnostics else result
