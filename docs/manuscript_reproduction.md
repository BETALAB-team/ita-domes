# Reproduce the ita-domes manuscript

This profile targets **Draft_manuscript_illustrated_2013_2022_geometry.docx**. The calibrated case uses the 2021 national balances and holds the selected temperatures fixed across both survey waves. Its evidence manifest records the document and input checksums.

## Run the result profile

Install the reporting package in Python 3.11 or newer. Unpack the checkpoint bundle so its `manuscript` directory is under `datasets`.

```powershell
python -m pip install .\itadomes_reproduction
python run.py manuscript
python run.py archetypes
```

The manuscript profile exports all 10 tables and 11 figures from the selected manuscript. It recomputes the national carrier comparison and the regional archetype, annual carrier, end-use, and summer electricity charts from the recorded case inputs. The validation checks the manuscript's 2.80% calibration deviation and the matched changes of +601, −1,678, and −169 ktoe for electricity, natural gas, and biomass.

Use `--tables-only` for the tables, reference figures, and numeric verification. Results and a SHA-256 manifest are under `output/manuscript`. Use `--datasets` before the profile name to select another input directory and `--output` after the profile name to select another output directory.

## Reclassify the households

Use the normalized 2013 and 2021 survey releases in `datasets/istat_microdata_2013.csv` and `datasets/istat_microdata_2021.csv`. Put the historical label file and the transfer parameters in `datasets/archetypes/historical_labels.csv` and `datasets/archetypes/archive_transfer_parameters.json`. The classifier applies the historical coordinates and centres used by the manuscript.

```powershell
python run.py archetypes --from-surveys
```

The classifier checks the analysis populations and compares all 80 regional share changes with the reporting checkpoints. Household assignments stay under the ignored `output` directory.

## Simulation entry points

The source checkout also exposes the existing `weather`, `paired`, `full-cohort`, `calibration`, and `stock-2021` workflows through `run.py`. Each accepts the underlying model's arguments, shown by `--help`. These workflows require the EUReCA environment and their survey, energy, weather and regional checkpoint inputs. The [paired survey guide](paired_survey_pilot.md) and [weather guide](era5_weather.md) describe their inputs and documented commands.

The manuscript profile starts from verified checkpoints. A fresh calibration and hourly simulation over both national stocks is a separate run. Keep survey microdata, historical household labels, weather downloads, checkpoints, and generated outputs in the ignored local directories.
