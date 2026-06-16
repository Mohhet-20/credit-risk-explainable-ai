print("Starting SHAP analysis...")

import pandas as pd
from pandas.api.types import is_string_dtype
import shap
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from xgboost import XGBClassifier

# -----------------------------------
# LOAD DATA
# -----------------------------------

data_path = Path(__file__).parent.parent / "data" / "credit.csv"
df = pd.read_csv(data_path)

# -----------------------------------
# HANDLE MISSING VALUES
# -----------------------------------

for column in df.columns:

    if df[column].dtype in ['int64', 'float64']:
        df[column] = df[column].fillna(df[column].median())

    else:
        df[column] = df[column].fillna(df[column].mode()[0])

# -----------------------------------
# ENCODE CATEGORICAL COLUMNS
# -----------------------------------

label_encoder = LabelEncoder()

for column in df.columns:
    if is_string_dtype(df[column]) or df[column].dtype == 'object':
        df[column] = df[column].fillna('missing').astype(str)
        df[column] = label_encoder.fit_transform(df[column])

# -----------------------------------
# FEATURES / TARGET
# -----------------------------------

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Encode target if it's categorical
if is_string_dtype(y) or y.dtype == 'object':
    y = label_encoder.fit_transform(y.fillna('missing').astype(str))

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# TRAIN XGBOOST MODEL
# -----------------------------------

model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------------
# FEATURE IMPORTANCE
# -----------------------------------

print("\nComputing SHAP values...")

explainer = shap.Explainer(model)
shap_values = explainer(X_test)

print("SHAP computation completed.")

# Print feature importance summary in terminal
print("\nSHAP Feature Importance (mean absolute values):")
feature_names = X_test.columns
mean_shap = shap_values.values.mean(axis=0)
for name, value in zip(feature_names, mean_shap):
    print(f"{name}: {value:.4f}")

# Create explainability folder if it doesn't exist
output_dir = Path(__file__).parent.parent / "explainability"
output_dir.mkdir(exist_ok=True)

# -----------------------------------
# SAVE SHAP SUMMARY PLOT
# -----------------------------------
print("\nGenerating SHAP summary plot...")
plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(output_dir / 'shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"SHAP summary plot saved to {output_dir / 'shap_summary.png'}")

# -----------------------------------
# SAVE SHAP LOCAL (FORCE PLOT FOR FIRST TEST SAMPLE)
# -----------------------------------
print("\nGenerating SHAP local (force) plot for first test sample...")
plt.figure()
# Create a force plot for the first test sample
shap.force_plot(explainer.expected_value, shap_values.values[0], X_test.iloc[0], matplotlib=True, show=False)
plt.tight_layout()
plt.savefig(output_dir / 'shap_local.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"SHAP local plot saved to {output_dir / 'shap_local.png'}")

print("\n✓ All SHAP visualizations saved successfully!")
