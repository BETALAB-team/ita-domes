"""Build historical province EPWs from the public ERA5 archive on AWS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from funcs.era5_weather import FIELDS, epw_path, read_sites, write_epw


SOURCE = "ERA5 via Earthmover"
FIELDS_ERA5 = ("t2m", "d2m", "sp", "tcc", "u10", "v10", "ssrd", "fdir", "tp")
YEARS = (2012, 2013, 2014, 2020, 2021, 2022)
OROGRAPHY = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
             "1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr")


def tiles(indexes, shape):
    groups = {}
    for index in indexes:
        key = tuple(i // n for i, n in zip(index, shape, strict=True))
        groups.setdefault(key, []).append(index)
    return groups


def take_tile(array, key, points, time):
    steps = array.encoding["chunks"][1:]
    starts = tuple(k * n for k, n in zip(key, steps, strict=True))
    y, x = starts
    ty, tx = steps
    slab = array.isel(valid_time=time, latitude=slice(y, y+ty), longitude=slice(x, x+tx)).to_numpy()
    return {point: slab[:, point[0]-y, point[1]-x] for point in points}


def land_points(ds, sites, time, workers):
    lat = ds.latitude.to_numpy()
    lon = ds.longitude.to_numpy()
    candidates = {}
    for site in sites:
        y = np.abs(lat - site["latitude"]).argmin()
        x = np.abs(lon - site["longitude"]).argmin()
        candidates[site["province"]] = [(i, j) for i in range(y-1, y+2) for j in range(x-1, x+2)]
    tile_groups = tiles(sorted({point for group in candidates.values() for point in group}),
                        ds.sst.encoding["chunks"][1:])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = pool.map(lambda item: take_tile(ds.sst, *item, slice(time, time+1)), tile_groups.items())
        dry = {point for chunk in chunks for point, val in chunk.items() if np.isnan(val[0])}
    points = {}
    for site in sites:
        province = site["province"]
        # ERA5 sea-surface temperature is missing over land.
        options = [point for point in candidates[province] if point in dry]
        if not options:
            raise ValueError(f"No nearby ERA5 land cell for {province}")
        points[province] = min(options, key=lambda p: (lat[p[0]]-site["latitude"])**2 +
                              ((lon[p[1]]-site["longitude"])*np.cos(np.deg2rad(site["latitude"])))**2)
    return points


def download(ds, sites, points, output, years, workers):
    time = pd.DatetimeIndex(ds.valid_time.to_numpy())
    tile_groups = tiles(sorted(set(points.values())), ds.t2m.encoding["chunks"][1:])
    spans = []
    for year in sorted(set(years)):
        if spans and year == spans[-1][1] + 1 and year - spans[-1][0] < 3:
            spans[-1] = (spans[-1][0], year)
        else:
            spans.append((year, year))
    cache = output / "era5_points"
    cache.mkdir(exist_ok=True)
    jobs = []
    for first, last in spans:
        start, end = time.searchsorted([f"{first}-01-01", f"{last+1}-01-01"])
        for key, group in tile_groups.items():
            for field in FIELDS_ERA5:
                target = cache / f"{first}_{last}_{key[0]}_{key[1]}_{field}.npz"
                jobs.append((key, group, field, slice(start, end), target))

    def fetch(job):
        key, group, field, period, target = job
        if not target.exists():
            values = take_tile(ds[field], key, group, period)
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **{f"{i}_{j}": value for (i, j), value in values.items()})
            tmp.replace(target)
        return target

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(fetch, jobs), 1):
            if n % 20 == 0 or n == len(jobs):
                print(f"ERA5 tile fields ready: {n}/{len(jobs)}", flush=True)
    lat = ds.latitude.to_numpy()
    lon = ds.longitude.to_numpy()
    sizes = ds.t2m.encoding["chunks"][1:]
    for year in years:
        first, last = next((a, b) for a, b in spans if a <= year <= b)
        span_start = time.searchsorted(f"{first}-01-01")
        start, end = time.searchsorted([f"{year}-01-01", f"{year+1}-01-01"])
        selected = slice(start-span_start, end-span_start)
        for site in sites:
            i, j = points[site["province"]]
            y, x = (idx//size for idx, size in zip((i, j), sizes, strict=True))
            fields = {}
            for field in FIELDS_ERA5:
                path = cache / f"{first}_{last}_{y}_{x}_{field}.npz"
                with np.load(path) as source:
                    fields[field] = source[f"{i}_{j}"][selected].astype(float)
            yield site, year, lat[i], lon[j], time[start:end], fields


def epw_data(site, time, fields, grid_lat, grid_lon):
    from pvlib.solarposition import get_solarposition

    sun = get_solarposition(time.tz_localize("UTC") - pd.Timedelta(minutes=30), grid_lat, grid_lon)
    zenith = np.deg2rad(sun.zenith.to_numpy())
    cosine = np.maximum(np.cos(zenith), 0.)
    ghi = np.maximum(fields["ssrd"], 0.) / 3600
    beam = np.clip(fields["fdir"] / 3600, 0, ghi)
    dni = np.clip(np.divide(beam, cosine, out=np.zeros_like(beam), where=cosine > .02), 0, 1367)
    dhi = ghi - np.minimum(dni*cosine, ghi)
    dry, dew = fields["t2m"]-273.15, fields["d2m"]-273.15
    dew = np.minimum(dew, dry)
    rh = np.clip(100*np.exp(17.625*dew/(243.04+dew) - 17.625*dry/(243.04+dry)), 0, 100)
    pressure = fields["sp"]/100
    direction = (270 - np.degrees(np.arctan2(fields["v10"], fields["u10"]))) % 360
    wind = np.hypot(fields["u10"], fields["v10"])
    cloud = np.clip(fields["tcc"], 0, 1)*100
    rain = np.maximum(fields["tp"], 0)*1000
    ordered = [dry, dew, rh, pressure, cloud, wind, direction, ghi, dhi, dni, rain]
    elevation = site.get("elevation", max(0., 44330*(1-(pressure.mean()/1013.25)**.1903)))
    return {"hourly_units": FIELDS, "utc_offset_seconds": 0, "elevation": elevation,
            "hourly": {**{name: np.round(v, 4).tolist() for name, v in zip(FIELDS, ordered, strict=True)},
                       "time": time.strftime("%Y-%m-%dT%H:%M").tolist()}}


def build(sites, output, workers, years=YEARS):
    import icechunk
    import xarray as xr

    output.mkdir(parents=True, exist_ok=True)
    storage = icechunk.s3_storage(bucket="earthmover-icechunk-era5", prefix="icechunkV2",
                                 region="us-east-1", anonymous=True)
    session = icechunk.Repository.open(storage).readonly_session("main")
    ds = xr.open_zarr(session.store, group="single/temporal", consolidated=False, chunks=None)
    times = pd.DatetimeIndex(ds.valid_time.to_numpy())
    points = land_points(ds, sites, times.searchsorted("2021-07-01"), workers)
    print(f"Assigned {len(sites)} province sites to {len(set(points.values()))} ERA5 land cells", flush=True)
    manifests = {year: [] for year in years}
    for site, year, grid_lat, grid_lon, time, fields in download(ds, sites, points, output, years, workers):
        province = site["province"]
        path = epw_path(output, year, province)
        if not path.exists():
            data = epw_data(site, time, fields, grid_lat, grid_lon)
            write_epw(path, site, year, data, source=SOURCE)
        manifests[year].append({**site, "year": year, "hours": 8760, "source_hours": len(time),
                                "grid_latitude": grid_lat, "grid_longitude": grid_lon,
                                "source": "https://registry.opendata.aws/earthmover-era5/",
                                "epw": path.relative_to(output).as_posix(),
                                "epw_sha256": sha256(path.read_bytes()).hexdigest()})
        if len(manifests[year]) == len(sites):
            (output/f"manifest_{year}.json").write_text(json.dumps(manifests[year], indent=2), encoding="utf-8")
            print(f"{year}: {len(sites)} provincial EPWs ready", flush=True)


def elevation_grid(output):
    from numcodecs import get_codec

    arrays = {}
    for name, chunk in (("latitude", "0"), ("longitude", "0"), ("geopotential_at_surface", "0.0")):
        target = output / f"{name}.npy"
        if not target.exists():
            with urlopen(f"{OROGRAPHY}/{name}/.zarray", timeout=30) as response:
                meta = json.load(response)
            assert meta["chunks"] == meta["shape"]
            with urlopen(f"{OROGRAPHY}/{name}/{chunk}", timeout=45) as response:
                data = response.read()
            if meta["compressor"] is not None:
                data = get_codec(meta["compressor"]).decode(data)
            array = np.frombuffer(data, dtype=meta["dtype"]).reshape(meta["shape"])
            np.save(target, array)
        arrays[name] = np.load(target)
    return arrays["latitude"], arrays["longitude"], arrays["geopotential_at_surface"]/9.80665


def adjust_epw(path, target, site_elevation, grid_elevation):
    with path.open(newline="", encoding="ascii") as stream:
        rows = list(csv.reader(stream))
    header, body = rows[:8], rows[8:]
    assert len(body) == 8760
    header[0][-1] = f"{site_elevation:.1f}"
    header[5][1] = "Copernicus ERA5 via Earthmover; 6.5 C/km grid-to-site adjustment; fixed CET."
    columns = np.array([(float(row[6]), float(row[8]), float(row[9]), float(row[22])) for row in body])
    dry, humidity, pressure, sky = columns.T
    dz = site_elevation - grid_elevation
    shifted = dry - .0065 * dz
    # Preserve relative humidity when adjusting the dew point.
    b = 17.625 * shifted / (243.04 + shifted) + np.log(np.maximum(humidity / 100, 1e-6))
    dew = 243.04 * b / (17.625 - b)
    shifted_pressure = pressure * np.exp(-9.80665 * dz / (287.05 * (273.15 + (dry+shifted)/2)))
    emissivity = .787 + .764 * np.log((dew + 273.15) / 273.15)
    emissivity *= 1 + .0224*sky - .0035*sky**2 + .00028*sky**3
    infrared = 5.670374419e-8 * emissivity * (shifted + 273.15)**4
    for row, t, td, p, ir in zip(body, shifted, dew, shifted_pressure, infrared, strict=True):
        row[6], row[7], row[9], row[12] = f"{t:.4f}", f"{td:.4f}", str(round(p)), str(round(ir))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".epw.tmp")
    with temporary.open("w", encoding="ascii", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)
    temporary.replace(target)


def adjust(raw, output, regional, years=YEARS):
    if raw.resolve() == output.resolve():
        raise ValueError("The elevation-adjusted EPWs require a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    lat, lon, elevation = elevation_grid(output)
    reference = json.loads((regional / "manifest_2012.json").read_text(encoding="utf-8"))
    reference_elev = {item["province"]: item["elevation_m"] for item in reference}
    for year in years:
        records = json.loads((raw / f"manifest_{year}.json").read_text(encoding="utf-8"))
        for site in records:
            province = site["province"]
            i = np.abs(lat-site["grid_latitude"]).argmin()
            j = np.abs(lon-site["grid_longitude"]).argmin()
            assert np.isclose(lat[i], site["grid_latitude"]) and np.isclose(lon[j], site["grid_longitude"])
            site_elevation = site["elevation"] if "elevation" in site else reference_elev[province]
            grid_elevation = float(elevation[i, j])
            assert np.isfinite(grid_elevation)
            target = output / site["epw"]
            if not target.exists():
                adjust_epw(raw / site["epw"], target, site_elevation, grid_elevation)
            site.update(site_elevation_m=site_elevation, grid_elevation_m=grid_elevation,
                        temperature_lapse_rate_c_per_km=6.5, grid_elevation_source=OROGRAPHY,
                        epw_sha256=sha256(target.read_bytes()).hexdigest())
        (output / f"manifest_{year}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"{year}: {len(records)} elevation-adjusted provincial EPWs ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sites", type=Path)
    mode.add_argument("--raw-epw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--years", nargs="+", type=int, default=YEARS)
    parser.add_argument("--regional-weather", type=Path, default=Path("output/weather/era5"))
    args = parser.parse_args()
    years = tuple(sorted(set(args.years)))
    if args.raw_epw is None:
        build(read_sites(args.sites), args.output, args.workers, years)
    else:
        adjust(args.raw_epw, args.output, args.regional_weather, years)
