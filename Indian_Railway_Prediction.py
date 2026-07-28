
#Indian Railway Predictive Maintenance Dataset Preprocessing 

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder

# Display all columns
pd.set_option('display.max_columns', None)

#Load  the dataset

df = pd.read_csv("Indian_Railway.csv")


print("Dataset Loaded Successfully!")


#Exploration

print("\nFirst 5 Records")
print(df.head())

print("\nLast 5 Records")
print(df.tail())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns.tolist())

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe(include='all'))

print("\nData Types")
print(df.dtypes)

#Handling Missing Values

print("\nMissing Values")
print(df.isnull().sum())

print("\nTotal Missing Values :", df.isnull().sum().sum())

# Numerical Columns
num_cols = df.select_dtypes(include=['number']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Categorical Columns
cat_cols = df.select_dtypes(include=['object']).columns

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After Handling")
print(df.isnull().sum().sum())

# Duplicate Rows


print("\nDuplicate Rows :", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("Shape After Removing Duplicates :", df.shape)

# Exploratory Data Analysis (EDA) 
# Target column
target_column = "maintenance_required"

if target_column in df.columns:

    print("\nTarget Column Distribution")
    print(df[target_column].value_counts())

    plt.figure(figsize=(6,4))
    sns.countplot(x=target_column, data=df)
    plt.title("Target Class Distribution")
    plt.show()

# Numerical Feature Histograms

numeric_columns = df.select_dtypes(include=np.number).columns

df[numeric_columns].hist(figsize=(18,15))

plt.tight_layout()

plt.show()

# Correlation Heatmap

plt.figure(figsize=(14,10))

corr = df[numeric_columns].corr()

sns.heatmap(corr,
            cmap="coolwarm",
            annot=False)

plt.title("Correlation Matrix")

plt.show()

# Boxplots for Numerical Features

for col in numeric_columns:

    plt.figure(figsize=(6,3))

    sns.boxplot(x=df[col])

    plt.title(col)

    plt.show()


# Encode Categorical Variables
print("\nEncoding Categorical Variables...")

encoder = LabelEncoder()

categorical_columns = df.select_dtypes(include=['object']).columns

for col in categorical_columns:

    df[col] = encoder.fit_transform(df[col])

print("\nEncoding Completed Successfully.")

print("\nEncoded Dataset")

print(df.head())

print("\nDataset Shape :", df.shape)

print("\nData Types After Encoding")

print(df.dtypes)

print("\nFirst 10 Encoded Records")

print(df.head(10))


# save the preprocessed dataset to a new CSV file


df.to_csv("railway_preprocessed.csv", index=False)

print("\nPreprocessed Dataset Saved Successfully!")