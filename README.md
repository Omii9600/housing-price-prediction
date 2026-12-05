# 🏠 House Price Prediction — a complete, honest ML case study

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-explainability-1f3b73)
![Notebook](https://img.shields.io/badge/Jupyter-fully%20executed-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omii9600/housing-price-prediction/blob/main/housing_price_prediction.ipynb)

Most house-price projects stop at "R² = 0.9". This one asks what a lender or appraiser would ask: **how wrong is a typical estimate, how sure is the model, and would it still work in a different year or a different region?**

Everything lives in **one fully-executed, commented notebook**: [`housing_price_prediction.ipynb`](housing_price_prediction.ipynb). It works through three classic datasets — **Ames (Iowa), Boston and California** — with leak-free scikit-learn pipelines, a hand-written ridge regression, online learning, an inflation-adjustment test, tuning, ensembles, prediction intervals, SHAP, and spatial and time-based validation.

![90% prediction intervals on unseen homes](images/08_prediction_intervals.png)

---

## At a glance

| | Result (586 unseen Ames homes) |
|---|---|
| **Typical error** | Median **4.9%** · MAE **$11,771** · RMSE **$18,337** (95% CI $15,391 – $21,178) |
| **Accuracy bands** | **81%** of estimates within 10% of the sale price · **96%** within 20% |
| **R²** | **0.958** |
| **Uncertainty** | 90% prediction intervals cover **93.0%** of unseen homes (median half-width ±16%) |
| **Different year?** | Train 2006–08 → test 2009–10: typical error rises (RMSLE 0.093 → 0.127) |
| **Different region?** (California) | Boosted model R² **0.79 → 0.68** when whole regions are held out |

---

## What's inside the notebook

| § | Topic | Takeaway |
|---|---|---|
| 3 | **Leak-free preprocessing** | Everything that learns from data lives inside pipelines; "NA" in `Pool QC` means *no pool*, not "unknown" |
| 4 | **Baselines on 3 datasets** | The best model family depends on the data: Ridge (Ames), Gradient Boosting (Boston), Random Forest (California) |
| 5 | **Ridge from scratch** | Gradient descent matches scikit-learn to 3×10⁻¹⁴; the original settings were simply under-trained |
| 7 | **Online learning** (`SGDRegressor`) | One pass gets within ~9% of the batch model; step size matters (a larger one diverged) |
| 8 | **Inflation adjustment** | Tested like-for-like in nominal dollars: **no consistent benefit** — and the trap of comparing errors on different price scales is shown explicitly |
| 9–10 | **Tuning and ensembles** | Tuning helped Gradient Boosting, not the forest; the optimised blend gives the forest weight 0; ensembles win on % error but not clearly on RMSE |
| 11 | **Prediction intervals** | Split-conformal intervals with *measured* coverage |
| 12 | **Diagnostics** | Residuals, Q-Q, collinearity (VIF), learning curve, permutation importance, SHAP |
| 13 | **Where it fails** | Neighbourhood-level accuracy and a train-on-the-past time split |
| 14 | **Spatial validation** | Random CV flatters flexible models on California |

---

## Highlights

### Honest ensemble comparison

Every model is scored on the same nominal-dollar test prices. The optimised blend's weights are fitted on out-of-fold training predictions and the blend was chosen *before* looking at the test set.

![Model comparison](images/07_model_comparison.png)

### Inflation adjustment: a like-for-like test

Adjusted prices are numerically larger, so their raw RMSE looks worse for no real reason. Converting predictions back to nominal dollars shows the adjustment changes RMSE by only a few hundred dollars either way.

![Inflation adjustment](images/06_inflation_adjustment.png)

### What drives the price?

![SHAP summary](images/12_shap_summary.png)

### Why a random split flatters the model (California)

![Random vs spatial CV](images/14_california_spatial_cv.png)

### Where does it go wrong?

![Diagnostics](images/09_diagnostics.png)

---

## Run it yourself

```bash
git clone https://github.com/Omii9600/housing-price-prediction.git
cd housing-price-prediction
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab housing_price_prediction.ipynb
```

Run time: roughly 15 minutes on a laptop (tuning and cross-validated ensembles are the slow part). Results are reproducible — one seed (42) is used throughout. `requirements-lock.txt` lists the exact versions the stored outputs were produced with.

## Repository structure

```
housing-price-prediction/
├── housing_price_prediction.ipynb   # the whole case study, executed, with commentary
├── data/
│   ├── AmesHousing.csv
│   ├── BostonHousing.csv
│   └── california_housing.csv
├── images/                          # every figure from the notebook
├── results/
│   ├── metrics_summary.json         # headline numbers
│   └── ames_test_results.csv        # all models on the Ames test set
├── requirements.txt
├── requirements-lock.txt
└── LICENSE
```

## Limitations

- The Ames test set has 586 homes, so RMSE is uncertain by about ±$3k; differences among the top models are not statistically meaningful.
- One city and five years: nothing here transfers to other markets or today's prices without retraining.
- Boston is small (404 training tracts) with a capped target; California is block-group medians capped at $500k.
- The CPI base index used for the inflation test is an assumption; it only rescales prices.
- Neighbourhood can proxy for demographics; a real valuation product would need a fairness review.
- The Boston feature `b` (derived from racial composition) is **excluded**; scikit-learn removed the dataset from its library for that reason.
- This is a demonstration, not an appraisal tool.

## Data & credits

- **Ames Housing:** Dean De Cock (2011), *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education.
- **Boston Housing:** Harrison & Rubinfeld (1978).
- **California Housing:** 1990 US Census block-group data (Pace & Barry, 1997).
- MIT licence covers the code. Check each dataset's terms before redistributing.

## Author

**Om** — Data Analyst · [GitHub @Omii9600](https://github.com/Omii9600) · [Portfolio](https://portfolio-website-self-983rgu537-om-b442.vercel.app/)
