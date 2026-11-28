# ==========================================
# EXPLORATORY DATA ANALYSIS (EDA)
# Dataset: Titanic Dataset from Kaggle
# Libraries: NumPy, Pandas, Matplotlib, Seaborn
# ==========================================

# STEP 1: Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("All libraries imported successfully!")

# STEP 2: Load Dataset

df = pd.read_csv("./src/Titanic-Dataset.csv")

print("\nFirst 5 Rows:")
print(df.head())

# STEP 3: Understand the Dataset

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nColumn Names:")
print(df.columns)

# STEP 4: Data Cleaning

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Fill missing Age values using median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values using mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Remove Cabin column because it has many missing values
df = df.drop(columns=["Cabin"], errors="ignore")

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# STEP 5: Statistical Analysis Using NumPy

print("\nNumerical Analysis:")

print("Mean Age:", np.mean(df["Age"]))
print("Median Age:", np.median(df["Age"]))
print("Maximum Fare:", np.max(df["Fare"]))
print("Minimum Fare:", np.min(df["Fare"]))

# STEP 6: Data Visualization

sns.set_theme(style="whitegrid")

# Graph 1: Survival Count
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Survived")
plt.title("Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.show()

# Graph 2: Age Distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="Age", bins=20, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Graph 3: Survival by Gender
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.show()

# Graph 4: Survival by Passenger Class
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.show()

# Graph 5: Correlation Heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 7))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# STEP 7: Final Insights

print("\nFINAL EDA INSIGHTS")

print("Total Passengers:", len(df))

print("Total Survivors:", (df["Survived"] == 1).sum())

print("Total Non-Survivors:", (df["Survived"] == 0).sum())

print("\nSurvival Rate (%):")
print(df["Survived"].mean() * 100)

print("\nAverage Age:", df["Age"].mean())

print("\nSurvival by Gender:")
print(df.groupby("Sex")["Survived"].mean() * 100)

print("\nSurvival by Passenger Class:")
print(df.groupby("Pclass")["Survived"].mean() * 100)

print("\nEDA Completed Successfully!")
