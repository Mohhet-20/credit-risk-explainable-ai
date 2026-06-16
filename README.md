# Credit Risk ML System

## Overview
A production-oriented credit risk prediction system with explainability, REST API, and Streamlit UI.

The repository contains dataset processing, model training, explainability analysis with SHAP, deployment-ready API and UI, plus GitHub-ready CI and code quality scaffolding.

## Repository Structure
```
credit-risk-ml-system/
├── .github/
│   └── workflows/
│       └── python-package.yml      # GitHub Actions workflow
├── app/                           # Deployment entrypoints
│   ├── api.py                     # FastAPI REST API
│   └── app.py                     # Streamlit interface
├── data/                          # Dataset storage
│   └── credit.csv                 # German Credit dataset
├── explainability/                # Explainability artifacts
│   ├── shap_local.png
│   ├── shap_summary.png
│   └── shap_bar_plot.png
├── legacy/                        # Archived duplicate scripts and artifacts
├── models/                        # Published model artifacts
│   └── credit_model_pipeline.pkl
├── notebooks/                     # Exploratory and analysis notebooks
├── src/                           # Application source code
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── training.py
│   ├── shap_analysis.py
│   └── eda.py
├── tests/                         # Automated repository tests
│   └── test_project_structure.py
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
└── test_components.py
```

## Highlights
- FastAPI endpoint in `app/api.py`
- Streamlit interface in `app/app.py`
- Model training pipeline in `src/training.py`
- Explainability via SHAP in `src/shap_analysis.py`
- Archived legacy root scripts in `legacy/`
- CI workflow for pytest in `.github/workflows/python-package.yml`

## Setup
### Requirements
- Python 3.8+
- `pip`

### Install
```bash
cd credit-risk-ml-system
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### Verify
```bash
pytest
python test_components.py
```

## Usage

### Train and save model pipeline
```bash
python src/training.py
```

### Run SHAP analysis
```bash
python src/shap_analysis.py
```

### Launch FastAPI
```bash
python app/api.py
```

or

```bash
uvicorn app.api:app --reload --port 8000
```

### Launch Streamlit UI
```bash
streamlit run app/app.py
```

## API Endpoints
- `GET /` — health check
- `GET /predict` — query-based prediction
- `POST /predict` — JSON prediction request

## Recommended GitHub Workflow
- Use `main` for production-ready code
- Open feature branches for new work
- Run `pytest` before every PR
- Keep root clean and maintain only entrypoints, package files, docs, and tests

## Contribution
See `CONTRIBUTING.md` for contribution guidelines.

## License
This project is licensed under the MIT License.
