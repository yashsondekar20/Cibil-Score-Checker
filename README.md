# Cibil-Score-Check

AI-based credit scoring and suggested credit limit Streamlit app

## Overview

This small Streamlit app trains simple Random Forest models on a local CSV dataset (`credit_data.csv`) to:
- predict a credit score category (classification)
- predict a suggested credit limit (regression)

The app provides a UI to enter customer fields and returns a predicted credit score and suggested limit.

## Files
- `app.py` — Streamlit application source
- `credit_data.csv` — training dataset (must be present in the same folder)

## Requirements
- Python 3.8+
- streamlit
- pandas
- numpy
- scikit-learn

You can create a venv and install dependencies:

```powershell
cd "D:\Python Projects\Cibil-Score-Check"
python -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process -Force
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit pandas numpy scikit-learn
```

## Run

```powershell
python -m streamlit run app.py
```

Open the URL shown by Streamlit (usually `http://localhost:8501`).

## Notes & Warnings
- The app trains models on startup using `credit_data.csv`. For production you should pre-train and persist models instead of training at runtime.
- Back up any important data — this repo is for demo/testing only.
