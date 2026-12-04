# Paired ita-domes survey pilot

The pilot pairs the 2013 ISTAT survey with 2012 ERA5 and the 2021 ISTAT survey
with 2020 ERA5. Both editions use the same 105 m² reference dwelling and HVAC
configuration from a 2013 Veneto record. The weather site and season rules are
chosen by region. The survey supplies household size, heating and cooling
operation, and the modeled appliance inputs. Differences between editions combine
weather and household inputs.

Eligible profiles have an archived A1–A4 label, 1–5 residents, valid heating
hours in all three time blocks, and frequent heating. Cooling cases require
frequent cooling with valid time blocks or the wave's documented unused routing.
The 2013 input uses the frozen archived labels. The 2021 input uses the new
archetype assignments from the 2021 reconstruction.

Each region and archetype is split into cooling users and non-users. Within
each populated stratum, the pilot picks the real record nearest the weighted
mean of the model inputs, scaled by their wave-wide standard deviations.
The selected profile carries the sum of the survey weights in its stratum.
This preserves the eligible cooling-use shares as well as the regional and
archetype shares. There are 158 cases in 2013 and 160 in 2021. Two 2013
cooling-use strata have no eligible support.

Both waves use the same ita-domes schedule construction routines with 21/10 °C
heating setpoints and 26 °C active cooling. The random timing seed is determined
by region, archetype and cooling stratum. Appliance estimates use the audited
reference parameters. The heating and cooling plots integrate positive and
negative hourly sensible zone loads separately. The appliance page reports
modeled annual electrical kWh. The regional matrices report results on the
reference dwelling. They are neither stock totals nor a validation against
measured bills.

## Reproduce

Generate the files in the [ERA5 workflow](era5_weather.md) first. Run from
the repository root in an environment that can load the existing 2013
envelope and user resources and the EUReCA `grins_model` branch. Use
`--analysis-source` to point to the local ISTAT analysis directory containing
the frozen labels, harmonized 2021 records, and appliance audit files.

```console
python -m funcs.paired_survey_pilot --analysis-source <local-istat-analysis> --output output/paired_pilot/paired_run
python -m funcs.report_paired_survey --run output/paired_pilot/paired_run
```

The simulation saves selected inputs and monthly and annual endpoints in
the run folder. The report step requires ReportLab, Matplotlib, and Times New
Roman. It writes two A4 PDFs under `output/pdf` with corresponding pages and
shared plot scales. Generated outputs stay local.

## Heating and electricity group swap

Replay the detailed cases in pairs to test the mean H/E inputs under the same
weather, physical dwelling, HVAC, occupancy, and cooling schedule:

```console
python -m funcs.he_group_swap --analysis-source <local-istat-analysis> --pilot output/paired_pilot/paired_run --output output/he_group_swap/paired_run
```

The surveyed dwelling type, macro-area, and A1–A4 label select H and E.
The 2013 arm uses Appendix A and Table 6 from the published paper. The
2021 arm uses the compact H1–H4 and E1–E5 assignment and its unweighted
group means. The dwelling used to choose the group is the surveyed dwelling.
The building used in the simulation is the common 105 m² reference dwelling.

The observed morning, afternoon, and night proportions within each H group
allocate its mean daily hours to those blocks. The scheduler varies whole-hour
block counts across heating days to achieve the fractional means. It uses the
baseline timing seed and heating season. The E-group annual electricity
scales the household's appliance components by a common factor, preserving
their proportions, the hourly shape, and the existing thermal gain fractions.
Cooling responds to changes in the sensible gains while its schedule stays fixed.

The annual files give useful heating and cooling demand and individual hourly
peaks by paired case. The hourly files give the weighted pilot load per
reference dwelling. The summary compares weighted annual means, the weighted
mean of dwelling-level peaks, and the peak of the weighted hourly load.
The paired baseline is checked against the archived pilot before reporting.

Add the annual H/E comparison and the 48-hour heating peak window to both
print editions:

```console
python -m funcs.report_paired_survey --run output/paired_pilot/paired_run --he-run output/he_group_swap/paired_run
```

## Reduced household records across different dwellings

```console
python -m funcs.reduced_household --analysis-source <local-istat-analysis> --year 2013 --output output/reduced_household/2013
python -m funcs.reduced_household --analysis-source <local-istat-analysis> --year 2021 --output output/reduced_household/2021
```

Draw one eligible record from each populated region, dwelling type and
cooling-use stratum with probability proportional to its ISTAT weight.
Each pair carries its stratum's total weight. The survey domains follow
the paired pilot. The reduced record retains dwelling model ID, region,
dwelling type, A1–A4, resident count and cooling inputs.

For 2013, the full arm uses the standard 2013 household preprocessing and
each record's archived building envelope and HVAC. For 2021, the full arm
uses the available household-level hours and modelled appliance components
with the pilot's harmonized operating assumptions. The physical model is
matched to a 2013 model in the same region by house category or apartment
floor, then by area and construction-period proximity. Matched physical
properties and equipment are proxies for the 2021 dwelling.

Both arms in each pair share the physical model, weather, controls, resident
count and cooling schedule. The reduced arm uses H-group block hours and
E-group electricity. Regional appliance shares are the ratios of weighted
component totals to weighted appliance electricity among the other eligible
households. In 2013 the regional calculation also preserves the legacy
MOIRAE gain conventions and supplies separate mean electric cooking gains.
The E-group total excludes cooking in both years.

Outputs include the compact records, shared lookup tables, regional mix,
per-dwelling paired results, and the hourly weighted load curves. The
summary reports signed bias, mean absolute error and root mean square
error relative to the detailed simulation. These are paired model
differences within each survey wave.

### All eligible households

```console
python -m funcs.reduced_household_full --analysis-source <local-istat-analysis> --year 2013 --pilot output/reduced_household --output output/reduced_household/full/2013
python -m funcs.reduced_household_full --analysis-source <local-istat-analysis> --year 2021 --pilot output/reduced_household --output output/reduced_household/full/2021
```

The full run uses 14,547 eligible 2013 records and 42,231 eligible 2021
records with their original household weights. The pilot directory supplies
the 2013 pilot case IDs and the 2021 regional appliance mix. The 2021 arm
uses the compact 2021 lookups and matched 2013 physical models.

The corrected 2013 CE calculation treats dryer and dishwasher code 98 as
occasional use. The model uses 12 cycles per year, the upper limit in
the survey response. The original H and E assignments and heating
targets define the groups. The rerun estimates E targets as unweighted
means of the corrected totals within the original E groups and updates
the regional mix outside the pilot sample. The legacy MOIRAE gain model
uses dryer and dishwasher counts as use indicators. That convention is
common to the full and reduced 2013 thermal calculations.

The hourly sensible-only 1C path requires Numba and the existing EUReCA
environment. It eliminates the surface and mass nodes from the native
thermal balance, retaining the native weather, solar forcing, warm-up,
equipment limits and thermostat logic. Its optional cache reuses fixed
dwelling terms and recalculates gains, cooling-dependent infiltration and
capacity for each case. This path produces zone sensible loads. Fuel
consumption and domestic hot water are outside its output contract.
The cached and uncached paths were checked against the standard solver
using the 397 paired pilot cases and both hourly weighted curves.

Run each survey year in its own output directory. Completed regional
checkpoints can be reused by repeating the same command. The 2013
simulation seeds cooling-schedule generation by region so interrupted
regions can be replayed. Every completed result includes one row per
eligible household and an hourly curve computed with the survey weights.

### 2021 appliance schedules

```console
python -m funcs.appliance_profiles_2021 --output output/appliance_profiles_2021
```

The 2021 appliance entry point reads the 2021 survey and uses the audited
2013 reference power and efficiency parameters. The export includes annual
end-use and internal-gain values plus the standard 8,760-hour shape. The
hourly kWh for a household is its annual kWh multiplied by the share for
each hour. Internal gains are exported before EUReCA applies its zone
gain coefficient. Less-than-weekly appliance use follows the audited
2021 assumption of 18 cycles per year. The profiles are modelled from
questionnaire inputs and the standard schedule.

### Corrected print editions

```console
python -m funcs.report_corrected_pairs --run output/reduced_household/full --prior <archived-full-run>
```

The report step packages the corrected paired CSV and prints annual demand,
hourly heating peaks, and absolute and relative errors on matching pages.

### CLIMA replication across weather years

The CLIMA editions use 2012-2014 weather with the 2013 survey and
2020-2022 weather with the 2021 survey. All six years use the same ERA5
sites. Each report contains the dwelling and appliance input tables,
the Eurostat national balance, and maps by end use and energy carrier
for both the full household and reduced H/E inputs.

```console
python -m funcs.era5_weather --years 2012 2013 2014 2020 2021 2022
python -m funcs.reduced_household_full --analysis-source <analysis-data> --year 2013 --weather-year 2014 --pilot output/reduced_household/20261110 --output output/clima_replication_20261111/2013_after/2014
python -m funcs.clima_energy --work output/clima_replication_20261111
python -m funcs.report_clima_replication --work output/clima_replication_20261111 --boundaries <ISTAT-regions-shapefile>
```

Repeat the paired run for 2013 and 2014 in the `2013_before` directory
with `--legacy-appliance-cycles`, in the `2013_after` directory without
that option, and for weather years 2021 and 2022 in the `2021` directory.
The accounting step reads the completed 2012 and 2020 runs from
`output/reduced_household`. The renderer requires `pyshp` and the ISTAT
regional shapefile with its companion files. The paired load results
and the energy accounts use separate files.

### Provincial weather

The province assignment uses the released autonomous-province codes
for Bolzano and Trento and the single province of Valle d'Aosta. Other
records are assigned within their region by a seeded weighted allocation.
The allocation targets the repository's provincial population proxy
(residential buildings times residents per building). The 110 model
provinces use the repository's legacy boundaries. Assignment is shared
by the paired inputs, by weather years, and by both 2013 editions.

The weather catalogue combines the original regional site coordinates
with locations from the archived CTI weather templates. The downloader
uses nearby land cells from [Earthmover's public ERA5 archive](https://registry.opendata.aws/earthmover-era5/)
and writes 8,760-hour EPWs. Dependencies include `icechunk`, `xarray`,
`zarr`, `pcodec` and `pvlib`. A separate step applies a fixed
6.5 °C/km temperature adjustment using ERA5 surface geopotential and
the site's elevation. For sites with no elevation in the catalogue, it
uses the existing regional ERA5 manifest for 2012. The simulation uses
the original regional heating and cooling seasons with each province's
hourly weather.

```console
python -m funcs.province_assignment --paired-root output/reduced_household/corrected_cycles_20261110 --output output/clima_provinces_20261111
python -m funcs.province_weather --sites resources/weather_data/era5_province_sites.json --output output/weather/era5_provinces
python -m funcs.province_weather --raw-epw output/weather/era5_provinces --output output/weather/era5_provinces_adjusted
python -m funcs.reduced_household_full --analysis-source <analysis-data> --year 2013 --weather-year 2014 --weather-dir output/weather/era5_provinces_adjusted --province-sites resources/weather_data/era5_province_sites.json --province-assignments output/clima_provinces_20261111/province_assignments_2013.csv --pilot output/reduced_household/20261110 --output output/clima_provinces_20261111/2013_after/2014 --legacy-output output/clima_provinces_20261111/2013_before/2014
python -m funcs.clima_energy --work output/clima_provinces_20261111 --province-weather
python -m funcs.report_clima_replication --work output/clima_provinces_20261111 --boundaries <ISTAT-regions-shapefile> --province-weather
```

Run all three weather years for each survey before building the reports.
For 2013, `--legacy-output` runs both electricity assumptions with a
shared full heating and cooling simulation. The provincial diagnostics CSV reports weighted heating hours,
simulated annual heating, and 18 °C heating degree days at the weather site.

### Weather years 2010–2025

The extended run holds the corrected 2013 stock and the 2021 stock fixed
across weather years. It uses the same household weights, province
assignment, and carrier accounting as the provincial comparison. For the
30-province configuration, the 30 provinces with measured weather
overrides in the original 2013 archive receive ERA5 every year. The other
80 retain the CTI typical-year weather. Their heating and cooling
results can be calculated once per stock and reused.

The national carrier CSV contains model estimates, benchmark values and
signed and absolute differences in ktoe. Eurostat provides the household
benchmark through 2024. The MASE 2025 national energy balance, Table 21,
provides 2025 electricity, natural gas and derived heat. The heatmaps
show model values and indicate unavailable comparisons with hatching.
