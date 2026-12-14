# Used Car Price Prediction

## Project Overview

Rusty Bargain, a used car sales service, is developing an application that allows customers to estimate the market value of their vehicles. This project develops and benchmarks supervised machine learning regression models using historical vehicle listings.

## Business Objective

Identify a model that balances three criteria:

- Prediction quality, measured using Root Mean Squared Error (RMSE) in euros.
- Training time.
- Prediction speed.

## Dataset

The original dataset contains 354,369 observations, 15 input features and one target variable (`Price`, in euros). Features include brand, model, vehicle type, registration year, power, mileage, fuel type, gearbox, repair status and listing metadata.

The expected local dataset path is `data/car_data.csv`. The repository is intended to include the dataset, subject to redistribution permission.

## Methodology

1. Data inspection and exploratory data analysis.
2. Data cleaning and feature engineering.
3. Training, validation and test splitting.
4. Model-specific preprocessing and baseline development.
5. Model training and controlled hyperparameter experiments.
6. Comparison of RMSE, training time and inference speed.
7. Final model selection and held-out test evaluation.
8. Business conclusions and limitations.

## Planned Models

- Dummy Regressor (additional baseline)
- Linear Regression (sanity check)
- Decision Tree Regressor
- Random Forest Regressor
- LightGBM Regressor
- CatBoost Regressor (optional)
- XGBoost Regressor (optional)

## Technologies

Python, pandas, NumPy, Matplotlib, scikit-learn, LightGBM, Jupyter and VS Code. CatBoost and XGBoost are optional extensions.

## Repository Structure

```text
used-car-price-prediction/
├── data/
│   └── car_data.csv
├── notebook.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Environment Setup

Clone the repository and open it in VS Code:

```bash
git clone https://github.com/pedrolocosta/used-car-price-prediction.git
cd used-car-price-prediction
code .
```

Using Anaconda Prompt, create and activate the dedicated environment:

```bash
conda create -n used-car-ml python=3.11 -y
conda activate used-car-ml
python -m pip install -r requirements.txt
python -m ipykernel install --user --name used-car-ml --display-name "Python (used-car-ml)"
```

Install the Python and Jupyter extensions in VS Code, open `notebook.ipynb`, and select the `Python (used-car-ml)` kernel. Ensure `data/car_data.csv` exists before running the notebook from top to bottom.

## Results

Pending model training and evaluation. Results will include validation RMSE, training time and inference time for each candidate, followed by final test results for the selected model.

## Project Status

In development — Sprint 13, MBA in Artificial Intelligence and Data Science, TripleTen.

## Author

Pedro Oliveira Costa — [GitHub](https://github.com/pedrolocosta)
