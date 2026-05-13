# What Drives the Price of a Used Car?

Analysis of 426K used car listings using the CRISP-DM framework. Builds and compares Linear Regression, Ridge, and Lasso models to identify the key drivers of used car prices and deliver actionable inventory recommendations for a used car dealership.

## 📓 Notebook

[11.1_car_price_model.ipynb](11.1_car_price_model.ipynb)

---

## Summary of Findings

All three models converged on the same key features, giving high confidence that these signals are genuine. **Manufacturer brand dominates** the top coefficients, followed by title status, condition, fuel type, and cylinder count. Age and odometer contribute meaningfully but are distributed across a scaled range.

### What to Avoid — consistently destroys value

| Feature | Finding |
|---------|---------|
| `title_status: parts only` | Strongest negative across all 3 models — buyers can't finance these |
| `condition: salvage` | Nearly as damaging as parts-only title |
| `condition: fair` | Meaningful price penalty vs good/excellent |
| Mercury, Saturn, Fiat, Morgan | Structural brand discount that reconditioning won't fix |

### What to Seek Out — consistently adds value

| Feature | Finding |
|---------|---------|
| Ferrari, Porsche, Tesla | Strong positive — premium brands command premium prices |
| Diesel fuel | Consistent positive across all 3 models |
| 10–12 cylinders | Performance/luxury signal — consistently priced higher |
| Datsun | Collector/classic market premium |

---

## Recommendations

1. **Title status is non-negotiable** — avoid `parts only` entirely
2. **Condition grading pays off** — reconditioning from `fair` to `good/excellent` has measurable ROI
3. **Stock diesel** — a consistent price premium across all models
4. **Be selective on manufacturer** — Mercury, Saturn, and Fiat carry brand-level discounts regardless of condition

---

## Approach

- **Framework:** CRISP-DM (Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment)
- **Dataset:** 426,880 used car listings from Kaggle (Craigslist)
- **Target:** `price` (log-transformed via `TransformedTargetRegressor`)
- **Features:** `car_age`, `odometer`, `condition`, `fuel`, `transmission`, `drive`, `type`, `title_status`, `manufacturer`, `cylinders`, `paint_color`
- **Models:** Linear Regression (baseline), Ridge (GridSearchCV), Lasso (GridSearchCV)
- **Validation:** 5-fold cross-validation + held-out test set
- **Metric:** RMSE — chosen because it penalises large pricing errors, which are especially costly in a dealership context
- **Best model:** Linear Regression — marginally best test RMSE, simplest to interpret

---

## Repository Structure

```
11.1_car_price_analysis/
├── 11.1_car_price_model.ipynb
├── README.md
├── data/
│   └── vehicles.csv
└── images/
    ├── crisp.png
    └── kurt.jpeg
```

## Data

`vehicles.csv` is included in the `data/` folder of this repository.

## Libraries

```python
numpy, pandas, matplotlib, seaborn
scikit-learn (Pipeline, ColumnTransformer, TransformedTargetRegressor,
              StandardScaler, OneHotEncoder, SimpleImputer,
              LinearRegression, Ridge, Lasso,
              train_test_split, cross_val_score, GridSearchCV)
```
