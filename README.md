# FENNI: Parametric micro-poro-mechanical surrogates for multiscale lung modelling

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/KaterinaSkardova/FENNI-Micro-macro-paper-demo/v1.0.1-paper)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24936791.svg)](https://doi.org/10.5281/zenodo.24936791)

Jupyter notebooks reproducing the figures and tables of the paper

> K. Škardová, A. Daby-Seesaram, M. Genet. *Finite element neural network interpolation: Parametric micro-poro-mechanical surrogates for multiscale lung modelling.*

The notebooks use [NeuROM v4.1.0](https://github.com/KaterinaSkardova/NeuROM/tree/v4.1.0) ([doi:10.5281/zenodo.24935012](https://doi.org/10.5281/zenodo.24935012)).

## Run online

Click the **Binder** badge above to open the notebooks in your browser, with nothing to install. The first launch can take several minutes while the environment is built.

Binder runs on a CPU with limited memory, so the training notebooks can be slow. Trained models are included in `Trained_models/`, so all figures can be reproduced alsowithout retraining.

## Notebooks

| Paper | Training | Evaluation / figures |
|---|---|---|
| Fig. 3–4, Tables 1 and 3 | `Notebook_Fig-3-4_Train_micro_model.ipynb` | `Notebook_Fig-3-4_Heatmap-multiple-runs.ipynb` |
| Fig. 5 | `Notebook_Fig-5_Train_micro_model.ipynb` | `Notebook_Fig-5_Heatmap-Lin-NH.ipynb` |
| Fig. 7 | `Notebook_Fig-5_Train_micro_model.ipynb` | `Notebook_Fig-7_Stress-Strain-curve.ipynb` |
| Fig. 9 | `Notebook_Fig-9_Train_micro_model.ipynb` | `Notebook_Fig-9_Heatmap-NH.ipynb` |
| Fig. 10 | `Notebook_Fig-10_Lung-training-param.ipynb`, `Notebook_Fig-10_Lung-training-non-param.ipynb`| |
| Table 5 | `Notebook_Fig-10_Lung-training-param.ipynb`, `Notebook_Fig-10_Lung-training-non-param.ipynb` | `Notebook_Table-5_Lung-evaluation.ipynb` |

## Repository contents

- `Configurations/` – training and model settings (`.toml`)
- `Geometries/` – meshes of the microstructure and the lung (`.msh`)
- `Trained_models/` – trained surrogates used in the paper
- `Numerical_solutions/` – reference FEM solutions
- `Results/` – training statistics used for Table 1
- `micro-macro-interactions/` – helper scripts for the organ-scale model
- `binder/` – environment specification

## Run locally

Requires Python 3.11 or later.

```bash
git clone https://github.com/KaterinaSkardova/FENNI-Micro-macro-paper-demo.git
cd FENNI-Micro-macro-paper-demo
pip install -r binder/requirements.txt
jupyter lab
```

The plotting code uses LaTeX for labels, so a LaTeX installation is needed to produce the figures locally.

## Citation

If you use this material, please cite the paper and the archived software:

- Notebooks: [doi:10.5281/zenodo.24936791](https://doi.org/10.5281/zenodo.24936791)
- NeuROM v4.1.0: [doi:10.5281/zenodo.24935012](https://doi.org/10.5281/zenodo.24935012)

## License

GPL-3.0. See [LICENSE](LICENSE).
