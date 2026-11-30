# SIREN for the Thermal Sharpening of Land Surface Temperature

## Introduction  
This repository is designed for the thermal sharpening of satellite land surface temperature (LST) over the surface urban heat island of Rome, namely the reconstruction of a 90 m temperature field from 720 m observations guided by 30 m optical covariates. The implemented methodology corresponds to the Sinusoidal Representation Network (SIREN) formulation, originally introduced by SITZMANN V., MARTEL J.N.P., BERGMAN A.W., LINDELL D.B., and WETZSTEIN G. (2020) in their paper *"Implicit Neural Representations with Periodic Activation Functions"* (Advances in Neural Information Processing Systems, 33, pp. 7462–7473, DOI: [10.5555/3495724.3496350](https://dl.acm.org/doi/10.5555/3495724.3496350)), together with its SIREN² variant, introduced by CHANDRAVAMSI H., SHENOY D.V., and FRANKEL S.H. (2025) in their paper *"Improving Accuracy and Efficiency of Implicit Neural Representations: Making SIREN a WINNER"* (Preprint, DOI: [10.48550/arXiv.2509.12980](https://doi.org/10.48550/arXiv.2509.12980)).

A SIREN is an implicit neural representation that encodes a signal as a continuous and differentiable function of its coordinates through sinusoidal activations, so that the field can be queried at any resolution. Here, a SIREN of the position models the heat island background, a smooth network of the NDVI and NDBI indices adds the land surface detail, and their sum is trained only on the coarse pixels through a block-average constraint, so that the observed means are preserved. SIREN² perturbs the initial weights according to the spectrum of the target, adapting the frequency content of the network to the signal. The reconstruction is assessed against the original resolution in terms of accuracy and effective resolution, in comparison with conventional interpolation and statistical sharpening.

## Getting Started
To set up the repository properly, follow these steps:

**1.** **Set Up the Python Environment**  
- To create and activate the virtual environment defined in `pyproject.toml` and `uv.lock`, execute the following command:
  ```bash
  uv sync
  source .venv/bin/activate  # On Windows use: .venv\Scripts\activate 
  ```

**2.** **Run the SIREN Implementation**  
- The `src/` folder contains the modular components of the SIREN implementation:
  - `config/`: Declares the paths of the project and loads the parameters of `config.toml`.
  - `services/`: Reads the open catalogue, the font of the figure, and the stored network weights.
  - `ingestion/`: Collects the pinned Landsat scene and the land cover tiles on a common 30 m grid.
  - `features/`: Calibrates temperature and spectral indices and builds the reference and the coarse input by block averaging.
  - `modeling/`: Defines the SIREN architecture, the SIREN² initialization, and the bicubic and TsHARP baselines.
  - `evaluation/`: Computes the mean absolute error, the effective resolution, and the remaining metrics against the reference.
  - `plotting/`: Renders the comparison of reference, input, and reconstructions.
  - `main.py`: Runs the SIREN implementation, stores the trained weights in the `models/` directory, and saves the figure in the `figures/` directory.
- The `config.toml` file holds every parameter of the project, and when `reuse_checkpoints` is enabled the weights in `models/` are restored instead of retrained.
- Run the following command to execute the full workflow:
  ```bash
  python -m src.main
  ```

## License  
This project is licensed under the **MIT License**, which allows for open-source use, modification, and distribution with minimal restrictions. For more details, refer to the file included in this repository.

Data sources:
- [Landsat](https://doi.org/10.5066/P9OGBGM6) data courtesy of the U.S. Geological Survey.
- [ESA WorldCover 10 m 2021 v200](https://doi.org/10.5281/zenodo.7254221) © ESA WorldCover project 2021, containing modified Copernicus Sentinel data (2021), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
