import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
data_path = Path(__file__).parent.parent / "data" / "credit.csv"
df = pd.read_csv(data_path)

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns)

print("\nDATA INFO:")
print(df.info())

print("\nSUMMARY STATISTICS:")
print(df.describe())

print("\nMISSING VALUES:")
print(df.isnull().sum())

# Target column
target_column = df.columns[-1]

print("\nTARGET VALUE COUNTS:")
print(df[target_column].value_counts())

# Plot target distribution
plt.figure(figsize=(6,4))
sns.countplot(x=target_column, data=df)
plt.title("Target Distribution")
plt.show()

# Numerical columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

# Histograms
for col in numerical_cols[:4]:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

# Correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df[numerical_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
