
import pandas as pd

# Load dataset
df = pd.read_csv("titanic.csv")

print("Original Dataset Shape:", df.shape)

# Remove unnecessary columns
df = df.drop(
    columns=["PassengerId", "Name", "Ticket", "Cabin"]
)

# Fill missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

# Convert categorical data
df["Sex"] = df["Sex"].map({
    "male": 0,
    "female": 1
})

# One-hot encoding
df = pd.get_dummies(
    df,
    columns=["Embarked"],
    dtype=int
)

print("\nPreprocessing Completed!")

print("New Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nProcessed Dataset:")
print(df.head())

# Save processed dataset
df.to_csv("processed_titanic.csv", index=False)

print("\nProcessed Dataset Saved Successfully!")
