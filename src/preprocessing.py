import pandas as pd
from pandas.api.types import is_string_dtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pathlib import Path


def main():
    # Load dataset
    data_path = Path(__file__).parent.parent / "data" / "credit.csv"
    df = pd.read_csv(data_path)

    print("\nFIRST 5 ROWS:")
    print(df.head())

    # Encode categorical columns and fill missing string values
    label_encoder = LabelEncoder()
    for column in df.columns:
        if is_string_dtype(df[column]) or df[column].dtype == "object":
            df[column] = df[column].fillna("missing")
            df[column] = label_encoder.fit_transform(df[column])

    print("\nENCODED DATA:")
    print(df.head())

    # Split features and target
    target_column = df.columns[-1]
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Encode target if it is string type
    if is_string_dtype(y) or y.dtype == "object":
        y = label_encoder.fit_transform(y.fillna("missing"))

    print("\nFEATURES SHAPE:")
    print(X.shape)

    print("\nTARGET SHAPE:")
    print(y.shape)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if len(y.unique()) > 1 else None,
    )

    print("\nTRAINING DATA SIZE:")
    print(X_train.shape)

    print("\nTEST DATA SIZE:")
    print(X_test.shape)

    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nSCALING COMPLETED")

    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    main()
