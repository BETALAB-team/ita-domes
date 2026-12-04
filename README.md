# ita-domes

This package contains a simulation tool for Italian residential building stock.

## How to install

The installation follows three steps:

1. As first step, you must create a new conda or venv environment. You can name it gtenv.

`conda create -n gtenv`

and activate it:

`conda activate gtenv`

2. As second step, install the libraries listed in the requirements file.

`pip install git+https://github.com/BETALAB-team/ita-domes#main`


3. Since the simulation relies on EUReCA, you need to install it inside `gtenv` as explained [here](https://github.com/BETALAB-team/EUReCA/tree/main).


## How to use

You can find the documentation on how to use the tool by opening two files locally with your browser:
1. A quick guide to start : `docs/quickstart.html` 
2. The full documentation : `docs/manual.html` .

For the 2012/2020 historical weather pilot, see the [ERA5 workflow](docs/era5_weather.md).

## How to cite

Vivian, J.; Prataviera, E.; Carnieletto, L.; Pasut, W.; Zarrella, A. A model to simulate the energy consumption of the Italian residential building stock with regional resolution. Proc. of the 27th REHVA World Congress - CLIMA 2025 Conference. Milan, 4-6 June 2025. https://www.research.unipd.it/handle/11577/3560800


## Acknowledgements

This study was funded by the European Union - NextGenerationEU, Mission 4, Component 2, in the framework of the [GRINS -Growing Resilient, INclusive and Sustainable](https://www.grins.it/) project (GRINS PE00000018 - (GRINS PE00000018 – CUP C93C22005270001). 
The views and opinions expressed are solely those of the authors and do not necessarily reflect those of the European Union, nor can the European Union be held responsible for them.

See the [manuscript reproduction guide](docs/manuscript_reproduction.md) for the packaged calibration, archetype and reporting profiles.
