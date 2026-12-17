# BSIT400 – Numerical Modelling of Electricity Demand in Nepal

Can population (P) and income (G, GDP per capita) explain Nepal's electricity demand (D)?
World Bank data for 1971–2014 (44 years). We train three models, test them on
years they have never seen, and use the best one to answer a planning question.

| Model | Equation |
|---|---|
| A linear | D = β₀ + β₁P + β₂G |
| B quadratic | D = β₀ + β₁P + β₂G + β₃G² |
| C interaction | D = β₀ + β₁P + β₂G + β₃PG |

Units: D in TWh, P in millions of people, G in thousands of current USD.

## Setup

```bash
pip install -r requirements.txt
```

## Run (from this folder)

| Command | Milestone | What it shows |
|---|---|---|
| `python Week1/Week1main.py` | Weeks 1–4 | Augmented matrix [A\|b], Gauss-Jordan and LU, break-even GDP with bisection and Newton |
| `python Week5/Week5main.py` | Week 5 | Lagrange and Newton divided-difference interpolation for an in-between region |
| `python Week6main.py` | Week 6 | Least-squares training, proof that E is minimised, GJ vs LU vs NumPy vs gradient descent |
| `python Week7/Week7.py` | Week 7 | R², adjusted R², AIC, leave-one-out error, PO plot, error propagation |
| `python Week8/final_results.py` | Week 8 | **All final results on the slides**: train/test comparison, break-even GDP for model C, bootstrap 95% range, error propagation for model C, figures |

Figures are saved in `figures/`.

## Modules

| File | Role |
|---|---|
| `Week1/Datainput.py` | Input module: reads the CSV and builds the augmented matrix [A\|b] and the normal equations |
| `Week1/Linearsolver.py` | **Matrix Solver**: Gauss-Jordan and LU decomposition (Doolittle), both with partial pivoting |
| `Week1/Rootfinder.py` | **Root-Finder**: bisection and Newton-Raphson, with a guard against zero slope |
| `Regression.py` | **Regression Engine** (class): builds XᵀX and Xᵀy, calls the Matrix Solver, predicts, residuals, gradient-descent check |
| `Week5/Interpolation.py` | Lagrange and Newton divided differences |
| `Week7/validation.py` | R², adjusted R², AIC, RMSE, leave-one-out, LU-based matrix inverse, coefficient standard errors, error propagation |
| `cleandataset/` | Scripts that made `Nepal_clean.csv` and `Nepal_model_ready.csv` from the World Bank file |

NumPy is used only to check our results and to measure condition numbers; every
solve, fit and root inside the models uses our own code.

## Main results (from `Week8/final_results.py`)

- Model C has the smallest error on 2001–2014: 0.67 TWh, against 1.82 for A and 4.31 for B.
- With 30 million people, 5 TWh needs a GDP per capita of about **USD 837**
  (95% bootstrap range USD 767–918). Bisection, Newton and the closed form agree.

## Limitations

- Only two drivers (P, G); the electricity data ends in 2014.
- G is in current (nominal) USD, so it includes inflation.
- Population is calculated as GDP ÷ GDP per capita, because the file had no population column.
- The 30 M / 5 TWh question lies outside the data (max 27 M people, 3.94 TWh), so it is an extrapolation.
- Model C's test R² is only 0.15: it beats A and B but explains little of the year-to-year change after 2000.

## Team

Yugal Sapkota · Ankit Neupane · Sujal Humagain
