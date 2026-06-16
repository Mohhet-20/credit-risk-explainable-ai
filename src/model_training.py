import pandas as pd
from pandas.api.types import is_string_dtype
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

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
# SPLIT FEATURES AND TARGET
# -----------------------------------

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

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
# FEATURE SCALING
# -----------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===================================
# LOGISTIC REGRESSION
# ===================================

print("\n==============================")
print("LOGISTIC REGRESSION")
print("==============================")

log_model = LogisticRegression()

log_model.fit(X_train_scaled, y_train)

y_pred_log = log_model.predict(X_test_scaled)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred_log))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_log))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_log))

# ===================================
# RANDOM FOREST
# ===================================

print("\n==============================")
print("RANDOM FOREST")
print("==============================")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred_rf))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))
