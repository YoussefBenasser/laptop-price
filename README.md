# Laptop Price Intelligence

A learning project that predicts laptop prices from hardware specifications using a scikit-learn preprocessing and modeling pipeline, with the goal of deploying the model as a FastAPI service in Docker on cloud infrastructure. A later phase plans to add a price-tracking pipeline for laptops sold in Tunisia.

## Highlights

- **Dataset validation:** Diagnosed synthetic-looking patterns in an initial 1,000-row dataset via baseline comparisons and correlation checks, then switched to a 1,303-row (1,274 deduplicated) real-world euro dataset.
- **Leakage-safe pipeline:** Parsed structured hardware features from raw text columns and wrapped numeric/categorical preprocessing inside a scikit-learn `Pipeline`.
- **Cross-validated modeling:** Evaluated a median baseline, Ridge, Random Forest, and HistGradientBoosting with 5-fold cross-validation (`random_state=42`), reaching a log-scale MAE of `0.1541` (`R^2 = 0.8913`).
- **Error analysis and sanity checks:** Audited predictions across price bands, laptop types, and brands on a 20% held-out test split, and verified RAM sensitivity behavior on the saved `models/laptop_price_v1.joblib` pipeline.

## Dataset

- **Source:** Kaggle "Laptop Price" dataset by Muhammet Varlı (prices in euros). The dataset is downloaded separately and is not committed to this repository.
- **Size:** 1,303 raw rows; 1,274 rows after removing duplicates.
- **Columns:** `Company`, `Product`, `TypeName`, `Inches`, `ScreenResolution`, `Cpu`, `Ram`, `Memory`, `Gpu`, `OpSys`, `Weight`, `Price_euros`. (`Product` and `laptop_ID` are dropped for modeling.)
- **License:** TODO: add dataset license from the Kaggle dataset page.

## Approach

- **Target transformation:** Models predict `log1p(Price_euros)` and convert predictions back to euros with `expm1`.
- **Feature engineering:** Extracts structured features from text columns:
  - Storage (from `Memory`): `ram_gb`, `ssd_gb`, `hdd_gb`, `flash_gb`, `hybrid_gb`
  - Display (from `ScreenResolution`): `res_w`, `res_h`, `ppi`, `touchscreen`, `ips`
  - Processor and graphics: `cpu_ghz`, `cpu_brand`, `cpu_family`, `gpu_brand`
  - Weight: parsed numerically from strings such as `"1.37kg"`
- **Preprocessing pipeline:** Uses a `ColumnTransformer` inside a scikit-learn `Pipeline` to prevent data leakage:
  - Numeric features (`Inches`, `Weight`, `ram_gb`, `ssd_gb`, `hdd_gb`, `flash_gb`, `hybrid_gb`, `res_w`, `res_h`, `ppi`, `touchscreen`, `ips`, `cpu_ghz`): median imputation (`SimpleImputer`) + standard scaling (`StandardScaler`).
  - Categorical features (`Company`, `TypeName`, `OpSys`, `cpu_brand`, `cpu_family`, `gpu_brand`): most-frequent imputation + one-hot encoding (`min_frequency=5`, `handle_unknown="ignore"`).
- **Evaluation:** 5-fold cross-validation with a fixed random seed (`42`), plus one held-out 20% test split.
- **Models compared:** Median baseline, Ridge, Random Forest, and HistGradientBoosting (`HistGradientBoostingRegressor` in the saved pipeline).

## Results

### 5-Fold Cross-Validation (Log Scale)

| Model | MAE (log) | R² (log) |
| --- | --- | --- |
| Baseline (median) | 0.5047 | -0.0076 |
| Ridge | 0.1920 | 0.8468 |
| Random Forest | 0.1554 | 0.8881 |
| Gradient Boosting | 0.1541 | 0.8913 |

A log-scale MAE of around `0.15` corresponds to roughly 15% average error. Random Forest and Gradient Boosting perform similarly and are statistically a tie.

### Held-Out Test Set (20% Split, Euros)

| Metric | Value |
| --- | --- |
| MAE (EUR) | TODO: add held-out test MAE in euros from `02_euro_baseline.ipynb` (Cell 7) |
| RMSE (EUR) | TODO: add held-out test RMSE in euros from `02_euro_baseline.ipynb` (Cell 7) |
| R² | TODO: add held-out test R² in euros from `02_euro_baseline.ipynb` (Cell 7) |

### Tuned Model Results

TODO: add `RandomizedSearchCV` results if present in `02_euro_baseline.ipynb`, or remove this subsection if not applicable. (Note: `models/laptop_price_v1.joblib` stores a `HistGradientBoostingRegressor` with `l2_regularization=5`, `learning_rate=0.15`, `max_depth=3`, `max_iter=500`, `min_samples_leaf=5`, `random_state=42`.)

### Permutation Importance (Top Features)

| Feature | Importance |
| --- | --- |
| `ram_gb` | 0.136 |
| `cpu_ghz` | 0.060 |
| `cpu_family` | 0.046 |
| `Weight` | 0.038 |
| `ssd_gb` | 0.034 |
| `TypeName` | 0.025 |
| `Company` | 0.018 |

Correlated features (such as screen size and resolution) share importance credit, so a low permutation score does not prove a feature is uninformative.

## Error Analysis

Error analysis was conducted on the held-out test set (~255 laptops):

- **Largest errors:** Mid-range Core i7 and Core M laptops are overestimated by up to ~70% because the current features do not capture CPU generation or exact GPU model. Rare high-end configurations are underestimated (for example, a 32 GB Xeon workstation by 58% and a 64 GB gaming laptop by 57%).
- **By price band:** The cheapest 25% of laptops show a +6% bias, while the priciest 25% show a -12.5% bias and the largest euro error (about 451 EUR on average).
- **By laptop type (mean absolute percentage error):**

| TypeName | Error |
| --- | --- |
| Notebook | 13.4% |
| Ultrabook | 17.0% |
| Workstation | 19.1% |
| Gaming | 20.2% |
| 2-in-1 | 20.5% |

Groups with fewer than 10 test laptops are noisy.

- **By brand (brands with at least 8 test laptops):** Asus has the highest error (23.5%), while Dell (11.0%) and Acer (10.7%) have lower error.
- **Hypotheses for improvement (not yet tested):** Add CPU generation/suffix, GPU model tier, and total storage capacity features.

### Saved Model Sanity Checks

A RAM sensitivity check on one base configuration (Acer Notebook, Core i7 7200U, 512 GB SSD, Intel HD 620) varying only RAM produces:

| RAM | Predicted Price (EUR) |
| --- | --- |
| 4 GB | 769 |
| 8 GB | 970 |
| 16 GB | 1,181 |
| 32 GB | 1,367 |
| 64 GB | 1,367 |

Predicted prices increase sensibly through 32 GB and flatten at 64 GB because the training set contains only one 64 GB laptop, and tree-based models cannot extrapolate beyond observed training values. Comparable laptops in the dataset (Acer, Core i7, 8 GB RAM; 14 rows) range from 689 to 1,260 EUR with a median of about 844 EUR, placing the 970 EUR prediction inside the observed range.

## Known Limitations

- **Small sample size:** 1,274 deduplicated rows leave rare, high-end configurations sparsely covered.
- **Static historical snapshot:** Prices come from a single past snapshot, so absolute euro values are outdated and do not reflect current market prices or prices in Tunisia.
- **Prediction uncertainty:** Outputs are best presented as a range (roughly +/-15%) rather than an exact point price.
- **Missing hardware granularity:** Current features do not include exact CPU generation/suffix or discrete GPU model tier.

## Lessons Learned

An initial 1,000-row dataset ("Laptop Price Explorer") appeared synthetic: the median-price baseline achieved a log-scale MAE of `0.2272`, and the best model reached only `0.2114` (about 7% better, with `R^2` around `0.14` in real units). Hardware specifications and prices showed little relationship, including unrealistic values such as 17.04-inch screens and evenly distributed CPU families. Comparing against a simple baseline and checking correlations exposed the issue early and motivated switching to the euro dataset.

In addition, models were not trained on scraped listings from Tunisian retailers because Tunisianet's `robots.txt` specifies `ai-train=no`. Planned scraping and price tracking will be restricted to private, low-rate price comparison.

## How to Run

1. Create and activate a virtual environment, then install dependencies:

   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   On Linux or macOS:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Download the Kaggle "Laptop Price" CSV and place it at `data/raw/laptops_euro.csv` (TODO: verify expected CSV path once `notebooks/02_euro_baseline.ipynb` is added).
3. Open `notebooks/02_euro_baseline.ipynb` in Jupyter (`jupyter notebook` or `jupyter lab`).
   TODO: add `notebooks/02_euro_baseline.ipynb` and populate `notebooks/00_synthetic_dataset_check.ipynb` (currently missing / empty in the repository).

## Project Structure

```text
laptop-price-tn/
├── data/                   # Local datasets (gitignored; downloaded separately)
├── db/
│   └── database.py         # SQLite database helpers (stub)
├── models/                 # Saved model artifacts (gitignored)
├── notebooks/
│   └── 00_synthetic_dataset_check.ipynb   # Placeholder (currently empty; 02_euro_baseline.ipynb TODO)
├── scrapers/
│   └── tunisianet.py       # Tunisianet scraper (stub)
├── tests/                  # Test suite directory (currently empty)
├── .gitignore
├── README.md
└── requirements.txt
```

## Roadmap

- Run feature engineering experiments (CPU generation/suffix, GPU model tier, total storage).
- Refactor notebook feature extraction into `src/features.py` and add a standalone training script.
- Build a FastAPI `/predict` endpoint.
- Containerize the service with Docker.
- Deploy to cloud hosting with CI/CD.
- Build a private, low-rate price-tracking pipeline for Tunisian retailers while respecting `robots.txt` and site terms.
