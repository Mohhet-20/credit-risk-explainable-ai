import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split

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
    if df[column].dtype in ["int64", "float64"]:
        df[column] = df[column].fillna(df[column].median())
    else:
        df[column] = df[column].fillna(df[column].mode()[0])

# -----------------------------------
# FEATURES / TARGET
# -----------------------------------

X = df.drop(columns=["Unnamed: 0", "Risk"])

y = df["Risk"].astype(str).map({"good": 0, "bad": 1})

y = y.fillna(0).astype(int)

numeric_features = ["Age", "Job", "Credit amount", "Duration"]
cat_features = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        (
            "cat",
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            cat_features,
        ),
    ]
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42,
            ),
        ),
    ]
)

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# -----------------------------------
# TRAIN MODEL PIPELINE
# -----------------------------------

pipeline.fit(X_train, y_train)

# -----------------------------------
# SAVE PIPELINE
# -----------------------------------

model_path = Path(__file__).parent.parent / "models" / "credit_model_pipeline.pkl"
joblib.dump(pipeline, model_path)

print(f"\nMODEL PIPELINE SAVED SUCCESSFULLY to {model_path}")
