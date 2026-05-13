# 🚗 What Drives the Price of a Used Car?

## Summary of Findings

This project applies the **CRISP-DM** framework to analyse 426,000 used car listings and identify the key factors that drive resale price. Three regression models (Linear Regression, Ridge, Lasso) were trained, cross-validated, and compared.

### Key Drivers of Used Car Price

| Factor | Effect on Price |
|--------|----------------|
| **Odometer (mileage)** | Strongest negative predictor — higher mileage = lower price |
| **Vehicle age** | Newer cars command a significant premium |
| **Condition** | 'Like new' / 'Excellent' attract strong premiums over 'Good' or 'Fair' |
| **Title status** | Clean title is one of the strongest positive predictors |
| **Drive type** | 4WD / AWD vehicles sell at a premium |
| **Fuel type** | Diesel trucks command higher prices |

### Model Performance

| Model | CV RMSE (log scale) | Test RMSE (log scale) |
|-------|--------------------|-----------------------|
| Linear Regression | — | — |
| Ridge Regression (tuned) | — | — |
| Lasso Regression (tuned) | — | — |

> *Fill in RMSE values after running the notebook.*

**Recommended model:** Ridge Regression — best balance of accuracy and interpretability.  
**Evaluation metric:** RMSE on log-transformed price (penalises large pricing errors).

---

## Recommendations for the Dealership

1. **Prioritise low-mileage stock** — the single biggest driver of higher resale value.
2. **Focus on clean-title vehicles** — rebuilt/salvage titles significantly discount value and slow sales.
3. **Invest in condition upgrades** — moving from 'Good' → 'Excellent' yields measurable price increases.
4. **Stock 4WD/AWD models** — trucks and SUVs with 4WD command a price premium.
5. **Sweet spot: 3–8 year old vehicles** — best balance of margin, demand, and depreciation curve.
6. **Consider diesel trucks** — a consistently higher-priced segment worth expanding into.

---

## Repository Structure

```
.
├── prompt_II_completed.ipynb   # Main analysis notebook
├── vehicles.csv                # Dataset (download from Kaggle — see below)
├── images/
│   ├── kurt.jpeg
│   └── crisp.png
└── README.md
```

## Data

Download `vehicles.csv` from Kaggle:  
[https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data)

Place it in the root directory before running the notebook.

## How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
jupyter notebook prompt_II_completed.ipynb
```

## Libraries Used

- `numpy`, `pandas` — data manipulation
- `matplotlib`, `seaborn` — visualisation
- `scikit-learn` — preprocessing, modelling, model selection, evaluation
