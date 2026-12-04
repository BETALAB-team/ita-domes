"""Fetch explicitly selected ERA5 point series and write 8760-hour EPWs."""

import argparse
import calendar
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time
from unicodedata import normalize
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

SITES_FILE = Path(__file__).resolve().parents[1] / "resources/weather_data/era5_sites.json"
ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
FIELDS = {
    "temperature_2m": "°C", "dew_point_2m": "°C", "relative_humidity_2m": "%",
    "surface_pressure": "hPa", "cloud_cover": "%", "wind_speed_10m": "m/s",
    "wind_direction_10m": "°", "shortwave_radiation": "W/m²",
    "diffuse_radiation": "W/m²", "direct_normal_irradiance": "W/m²",
    "precipitation": "mm",
}


def read_sites(path=SITES_FILE):
    sites = json.loads(Path(path).read_text(encoding="utf-8"))
    provinces = set()
    for site in sites:
        province = site["province"]
        if not re.fullmatch(r"[A-Z]{2}", province) or province in provinces:
            raise ValueError(f"Invalid or duplicate province code: {province}")
        if not (-90 <= site["latitude"] <= 90 and -180 <= site["longitude"] <= 180):
            raise ValueError(f"Invalid coordinates for {province}")
        provinces.add(province)
    if not sites:
        raise ValueError("The site catalog is empty")
    return sites


def epw_path(directory, year, province):
    return Path(directory) / str(year) / f"{province}_{year}_ERA5.epw"


def fetch_batch(sites, year):
    query = {
        "latitude": ",".join(str(site["latitude"]) for site in sites),
        "longitude": ",".join(str(site["longitude"]) for site in sites),
        "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
        "models": "era5", "timezone": "GMT", "wind_speed_unit": "ms",
        "cell_selection": "land", "hourly": ",".join(FIELDS),
    }
    url = f"{ENDPOINT}?{urlencode(query)}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as response:
                result = json.load(response)
            break
        except (URLError, TimeoutError) as error:
            if attempt == 2 or isinstance(error, HTTPError) and error.code not in {502, 503, 504}:
                raise
            time.sleep(2 ** attempt)
    records = result if isinstance(result, list) else [result]
    if len(records) != len(sites):
        raise ValueError(f"Expected {len(sites)} site responses, received {len(records)}")
    for site, record in zip(sites, records):
        if math.hypot(record["latitude"] - site["latitude"],
                      record["longitude"] - site["longitude"]) > 1:
            raise ValueError(f"Returned grid point is too far from {site['province']}")
    return url, records


def epw_rows(data, year):
    """Map UTC end times to preceding CET hours and discard 29 February."""
    first = datetime(year, 1, 1)
    hours = 24 * (365 + calendar.isleap(year))
    hourly = data["hourly"]
    if data["utc_offset_seconds"] != 0 or len(hourly["time"]) != hours:
        raise ValueError("Expected a complete UTC calendar year")
    for field, unit in FIELDS.items():
        if data["hourly_units"].get(field) != unit or len(hourly[field]) != hours:
            raise ValueError(f"Invalid units or number of values for {field}")

    for i, timestamp in enumerate(hourly["time"]):
        expected = first + timedelta(hours=i)
        if datetime.fromisoformat(timestamp) != expected:
            raise ValueError(f"Missing or misordered UTC hour at {timestamp}")
        # CET hour start is UTC endpoint + 1 h (zone offset) - 1 h (interval).
        if expected.month == 2 and expected.day == 29:
            continue
        values = [hourly[field][i] for field in FIELDS]
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
            raise ValueError(f"Missing or nonfinite weather at {timestamp}")
        dry, dew, rh, pressure, cloud, wind, direction, ghi, dhi, dni, rain = values
        if not (0 <= rh <= 100 and 0 <= cloud <= 100 and 0 <= direction <= 360
                and 0 < pressure and min(wind, ghi, dhi, dni, rain) >= 0):
            raise ValueError(f"Weather value outside expected physical bounds at {timestamp}")
        # EnergyPlus Clark–Allen/Walton estimate. Total cloud is the opaque-cover proxy.
        sky = round(cloud / 10)
        emissivity = (0.787 + 0.764 * math.log((min(dew, dry) + 273.15) / 273.15))
        emissivity *= 1 + 0.0224 * sky - 0.0035 * sky ** 2 + 0.00028 * sky ** 3
        infrared = round(5.670374419e-8 * emissivity * (dry + 273.15) ** 4)
        # W/m² mean for a one-hour interval is numerically equal to Wh/m².
        yield [
            year, expected.month, expected.day, expected.hour + 1, 60, "?9" * 29,
            dry, dew, rh, round(pressure * 100), 9999, 9999, infrared,
            ghi, dni, dhi, 999999, 999999, 999999, 9999,
            direction, wind, sky, sky, 9999, 99999, 9, 999999999,
            999, 0.999, 999, 99, 999, rain, 99,
        ]


def write_epw(path, site, year, data, *, source="ERA5 via Open-Meteo"):
    rows = list(epw_rows(data, year))
    assert len(rows) == 8760
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".epw.tmp")
    site_name = normalize("NFKD", site["site"]).encode("ascii", "ignore").decode("ascii")
    with temporary.open("w", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows([
            ["LOCATION", site_name, site["province"], "ITA", source, "999999",
             site["latitude"], site["longitude"], 1, data["elevation"]],
            ["DESIGN CONDITIONS", 0],
            ["TYPICAL/EXTREME PERIODS", 0],
            ["GROUND TEMPERATURES", 0],
            ["HOLIDAYS/DAYLIGHT SAVINGS", "No", 0, 0, 0],
            ["COMMENTS 1", f"Copernicus {source}. Fixed CET. Feb 29 omitted."],
            ["COMMENTS 2", "Sky IR estimated with Clark-Allen/Walton. Total cloud used as opaque cover."],
            ["DATA PERIODS", 1, 1, "Data", calendar.day_name[datetime(year, 1, 1).weekday()], "1/1", "12/31"],
        ])
        writer.writerows(rows)
    temporary.replace(path)


def build_year(sites, year, output):
    """Cache full UTC responses so EPWs can be regenerated offline."""
    output = Path(output)
    cache = output / "raw" / str(year)
    cache.mkdir(parents=True, exist_ok=True)
    uncached = [site for site in sites if not (cache / f"{site['province']}.json").is_file()]
    for start in range(0, len(uncached), 4):
        batch = uncached[start:start + 4]
        print(f"Fetching {year}: {', '.join(site['province'] for site in batch)}", flush=True)
        url, results = fetch_batch(batch, year)
        for site, result in zip(batch, results):
            record = {"request_url": url, "site": site, "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                      "data": result}
            path = cache / f"{site['province']}.json"
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(record), encoding="utf-8")
            temporary.replace(path)
    manifest = []
    for site in sites:
        province = site["province"]
        raw_path = cache / f"{province}.json"
        raw = raw_path.read_bytes()
        record = json.loads(raw)
        if record["site"] != site:
            raise ValueError(f"Cached coordinates differ for {province}; use a new output directory")
        data = record["data"]
        path = epw_path(output, year, province)
        write_epw(path, site, year, data)
        manifest.append({
            **site, "year": year, "hours": 8760, "source_hours": len(data["hourly"]["time"]),
            "grid_latitude": data["latitude"], "grid_longitude": data["longitude"], "elevation_m": data["elevation"],
            "retrieved_utc": record["retrieved_utc"], "request_url": record["request_url"],
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "epw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "epw": path.relative_to(output).as_posix(),
        })
        print(f"Wrote {path}", flush=True)
    manifest_name = f"manifest_{year}.json"
    (output / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def export_household_assignments(output):
    """Export the pilot mapping for both releases, without copying survey fields."""
    from funcs.aux_functions import regioni
    from funcs.datasets import survey_path

    sites = read_sites()
    provinces = {site["region"]: site["province"] for site in sites}
    for survey_year, weather_year in ((2013, 2012), (2021, 2020)):
        source = survey_path(survey_year)
        destination = output / f"household_weather_{survey_year}.csv"
        temporary = destination.with_suffix(".csv.tmp")
        missing = [province for province in provinces.values()
                   if not epw_path(output, weather_year, province).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {weather_year} EPWs for: {', '.join(missing)}")
        seen = set()
        with source.open(encoding="utf-8-sig", newline="") as survey, temporary.open(
            "w", encoding="utf-8", newline=""
        ) as target:
            dialect = csv.Sniffer().sniff(survey.readline(), delimiters=";^,")
            survey.seek(0)
            reader = csv.DictReader(survey, dialect=dialect)
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow(["household_id", "survey_region_code", "region", "weather_province",
                             "weather_year", "epw"])
            for row in reader:
                if survey_year == 2013:
                    household, code = row["id"], int(row["reg"])
                    region_code = code
                else:
                    household, code = row["ID_RECORD"], int(row["REGIO"])
                    if code not in {41, 42} and code not in range(10, 201, 10):
                        raise ValueError(f"Unknown 2021 survey region code: {code}")
                    region_code = 4 if code in {41, 42} else code // 10
                household = household.strip()
                if not household or household in seen:
                    raise ValueError(f"Missing or duplicate household ID in {source}")
                seen.add(household)
                region = regioni[region_code]
                province = provinces[region]
                path = epw_path(output, weather_year, province)
                writer.writerow([household, code, region, province, weather_year,
                                 path.relative_to(output).as_posix()])
        temporary.replace(destination)
        print(f"Assigned {len(seen):,} households from {survey_year} to {weather_year} weather: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, default=[2012, 2020])
    parser.add_argument("--sites", type=Path, default=SITES_FILE)
    parser.add_argument("--provinces", nargs="+", help="Optional subset of province codes")
    parser.add_argument("--output-dir", type=Path, default=Path("output/weather/era5"))
    parser.add_argument("--assign-households", action="store_true",
                        help="Also export the 2013→2012 and 2021→2020 household mappings")
    args = parser.parse_args()
    if args.assign_households and (args.sites.resolve() != SITES_FILE.resolve() or args.provinces):
        parser.error("--assign-households requires the complete default regional catalog")
    sites = read_sites(args.sites)
    if args.provinces:
        missing = set(args.provinces) - {site["province"] for site in sites}
        if missing:
            parser.error(f"Unknown provinces: {', '.join(sorted(missing))}")
        sites = [site for site in sites if site["province"] in args.provinces]
    for year in args.years:
        build_year(sites, year, args.output_dir)
    if args.assign_households:
        export_household_assignments(args.output_dir)


if __name__ == "__main__":
    main()
