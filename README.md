# Mineral Prospects in Zambia

This project uses maps and machine learning to highlight areas in northern Zambia that may be worth exploring for copper and cobalt. It covers the study area between 25°E–29°E and 11.5°S–13.5°S.

The project focuses on two common problems in mineral exploration models:

1. **Nearby samples can make a model look better than it is.** Samples close together often share similar geology. We test models on separate geographic areas to reduce this effect.
2. **A probability alone does not show how reliable a prediction is.** We estimate uncertainty as well as prospectivity, so exploration teams can see where results are more or less certain.

> **Data note:** Deposit locations and the Zambia boundary are included in `data/external/`. See the files and project documentation for their sources and details.

![Study Area and Katangan Supergroup Geology](docs/figures/fig01_study_area_and_geology.png)

---

## The geology behind the maps

The project combines several types of geological evidence rather than relying only on location. These include:

- **Basement highs and domes:** These are raised areas of older rock that may help guide mineral-forming fluids.
- **Rock layers that can trap minerals:** Some copper-bearing deposits are associated with particular rock layers and chemical conditions.
- **Faults:** Faults are cracks in the Earth's crust. They can provide routes for mineral-bearing fluids.
- **Geochemical and geophysical signs:** Copper and cobalt measurements, magnetic data, and nearby sample patterns can point to possible mineralization.

![Geochemical and Geophysical Anomalies](docs/figures/fig02_geochem_geophysics_anomalies.png)

---

## How the models are tested

The project compares three machine-learning models: Logistic Regression, Random Forest, and XGBoost. The models are tested on separate geographic blocks, which helps avoid giving an overly optimistic result when nearby samples appear in both training and test data.

Only about 8.24% of the recorded locations are positive examples. Because of this imbalance, accuracy alone is not useful: a model that labels every location as negative would still be more than 91% accurate.

| Model | Spatial ROC-AUC | Spatial PR-AUC | Random CV PR-AUC | Precision | Recall | F1 Score | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | `0.754` | `0.335` | `0.373` *(+0.038)* | **`0.404`** | `0.286` | `0.335` | **`0.080`** |
| **Random Forest** | `0.764` | `0.346` | `0.390` *(+0.044)* | `0.346` | `0.398` | **`0.370`** | `0.101` |
| **Logistic Regression** | **`0.794`** | **`0.379`** | `0.402` *(+0.023)* | `0.191` | **`0.675`** | `0.298` | `0.171` |

The random cross-validation scores are included for comparison. They are higher than the spatial scores, which shows why testing on separate geographic areas matters.

We keep all three models because they help in different ways. Logistic Regression finds more of the known occurrences, while Random Forest and XGBoost can capture more complex relationships between geological signals. These maps are for exploration planning; they do not confirm that a mineral deposit is present.

![Model Performance and Feature Importance](docs/figures/fig03_model_performance_and_importance.png)

---

## Uncertainty and exploration priorities

The project repeats model training on different samples of 25 km geographic blocks. This helps show how much predictions may change when the training data changes.

The results are grouped into simple priority levels:

- **Priority 1 — Higher prospectivity, higher confidence:** The model gives a higher score and the results are consistent across runs.
- **Priority 2 — Higher prospectivity, some uncertainty:** The model gives a promising score, but the result varies more. More local data may help.
- **Priority 3 — Possible target, limited data:** The available data is incomplete or uncertain, but geological evidence suggests the area may deserve further study.
- **Background — Lower prospectivity:** The model gives a low score, so the area is a lower priority based on current data.

![Prospectivity, Uncertainty, and Exploration Targets](docs/figures/fig04_prospectivity_uncertainty_targets.png)

---

## Project files

```text
mineral-prospects/
├── configs/config.yaml                    # Study area and model settings
├── data/
│   ├── external/                          # Source data used by the project
│   └── processed/                         # Generated maps, tables, and reports
├── docs/figures/                          # Images used in this README
├── notebooks/                             # Step-by-step analysis notebooks
├── src/
│   ├── data/                              # Data loading and cleaning
│   ├── features/                          # Geological and spatial measurements
│   ├── models/                            # Model training and testing
│   └── visualization/                     # Static figures and interactive maps
├── tests/                                 # Automated checks
└── run_pipeline.py                        # Runs the full analysis
```

---

## Run the project

These commands use PowerShell on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run the tests
python -m pytest tests/ -v

# Run the full analysis
python run_pipeline.py
```

When the pipeline finishes, open `data/processed/zambia_exploration_targets_interactive.html` in a browser to view the interactive map.
