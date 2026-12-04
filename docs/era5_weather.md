# Historical ERA5 weather pilot

This workflow creates a point EPW for each listed province and weather year. The initial
catalog uses one representative site in each of the 20 model regions, generally the
regional capital. Trentino-Alto Adige uses Trento and Veneto uses Venezia Mestre.
Coordinates are representative urban points. The results are regional weather proxies,
with no inference of a household's actual province. The complete mapping is in
[era5_sites.json](../resources/weather_data/era5_sites.json).

## Fetch weather and assign households

From the repository root:

```console
python -m funcs.era5_weather --years 2012 2020 --assign-households
```

The downloader requests the explicit `era5` model from the
[Open-Meteo historical archive](https://open-meteo.com/en/docs/historical-weather-api).
It stores full source responses, request URLs, requested and returned coordinates,
and file hashes under `output/weather/era5`. Subsequent runs reuse the cache. The
assignment export uses the repository's 2013 and 2021 survey files. It assigns 2013
households to 2012 weather and 2021 households to 2020 weather. Both Trento and
Bolzano survey codes map to Trentino-Alto Adige and use the Trento weather file.

To build a separate province file, use a catalog with the same JSON fields and the
repository's two-letter province code. Use a separate output directory to keep
the regional pilot intact:

```console
python -m funcs.era5_weather --sites local_province_sites.json --years 2012 2020 --output-dir output/weather/era5_provinces
```

The source is gridded [Copernicus ERA5 reanalysis](https://doi.org/10.24381/cds.adbb2d47)
served with Open-Meteo's land cell selection and default elevation handling.
The EPW uses fixed local standard time (UTC+1). Preceding-hour radiation is assigned
to the interval it describes. Both source years have 8,784 hours. February 29 is
omitted from the EPW for compatibility with the simulator's 8,760-hour household
schedules. The full weather series remains in the cache. The EPWs retain their
source-year labels and EUReCA loads the values on the model's 365-day 2023 calendar.
Radiation is supplied as one-hour energy per area. Station pressure is converted
from hPa to Pa. Horizontal sky infrared is estimated with the EnergyPlus
Clark–Allen/Walton relation using total cloud as a proxy for opaque cloud cover.
Optional unavailable EPW fields use missing-value markers. See the
[EnergyPlus EPW field definitions](https://energyplus.readthedocs.io/en/stable/auxiliary-programs/auxiliary-programs.html#energyplus-weather-file-epw-data-dictionary).

## Use the weather in ita-domes

With the project and its EUReCA `grins_model` dependency installed:

```console
python simulation.py --era5-dir output/weather/era5 --weather-year 2012
```

The option loads EPWs directly and gives each 2013 record the mapped weather province.
Selecting `--weather-year 2020` uses 2020 weather with the same 2013 household inputs.
The 2021 assignment file is prepared for the later survey input adapter. The first
pilot applies only a weather substitution. Appliance calculations, envelope inputs,
and the model's existing heating and cooling season settings follow the existing code.
The default simulator call continues to select provinces from the census distribution
and load the legacy weather. Generated files and household assignments are local
outputs under the repository's ignored `output/` folder.

The [paired survey pilot](paired_survey_pilot.md) uses these EPWs to compare the
2013 and 2021 survey profiles in a common reference dwelling.
