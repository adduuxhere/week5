
import pandas as pd

# Load Titanic Dataset
df = pd.read_csv("titanic.csv")

print("Dataset Downloaded Successfully!")

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())
