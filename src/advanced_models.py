import pandas as pd
from pandas.api.types import is_string_dtype
from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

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
# XGBOOST MODEL
# ===================================

print("\n==========================")
print("XGBOOST MODEL")
print("==========================")

xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

xgb_model.fit(X_train_scaled, y_train)

# Predictions
y_pred = xgb_model.predict(X_test_scaled)

# Accuracy
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ===================================
# CROSS VALIDATION
# ===================================

print("\n==========================")
print("CROSS VALIDATION")
print("==========================")

cv_scores = cross_val_score(
    xgb_model,
    X_train_scaled,
    y_train,
    cv=5,
    scoring='accuracy'
)

print("\nCross Validation Scores:")
print(cv_scores)

print("\nAverage CV Accuracy:")
print(cv_scores.mean())
