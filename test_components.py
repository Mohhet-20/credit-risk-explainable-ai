#!/usr/bin/env python
import sys
import os
from pathlib import Path

print("\n=== COMPONENT STATUS CHECK ===\n")

# 1. EDA
try:
    from src.eda import *
    print("✓ EDA: YES")
except:
    print("✗ EDA: NO")

# 2. Preprocessing
try:
    from src.preprocessing import main
    print("✓ Preprocessing: YES")
except Exception as e:
    print(f"✗ Preprocessing: NO - {str(e)[:50]}")

# 3. Logistic Regression
try:
    import sklearn
    print("✓ Logistic Regression: YES (sklearn available)")
except:
    print("✗ Logistic Regression: NO")

# 4. Random Forest
try:
    import sklearn
    print("✓ Random Forest: YES (sklearn available)")
except:
    print("✗ Random Forest: NO")

# 5. XGBoost
try:
    import joblib
    model_path = Path('models/credit_model_pipeline.pkl')
    if model_path.exists():
        model = joblib.load(model_path)
        print("✓ XGBoost: YES")
    else:
        print("✗ XGBoost: NO - model file not found")
except Exception as e:
    print(f"✗ XGBoost: NO - {str(e)[:50]}")

# 6. SHAP
try:
    import shap
    shap_files = list(Path('explainability').glob('*.png'))
    if len(shap_files) > 0:
        print("✓ SHAP: YES")
    else:
        print("✗ SHAP: NO - no visualizations found")
except Exception as e:
    print(f"✗ SHAP: NO - {str(e)[:50]}")

# 7. FastAPI
try:
    from fastapi import FastAPI
    import uvicorn
    print("✓ FastAPI: YES")
except Exception as e:
    print(f"✗ FastAPI: NO - {str(e)[:50]}")

# 8. Streamlit
try:
    import streamlit
    print("✓ Streamlit: YES")
except Exception as e:
    print(f"✗ Streamlit: NO - {str(e)[:50]}")

print("\n" + "="*40 + "\n")
