import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data/StudentsPerformance.csv")
print("First 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())


print("\nAverage Scores by Gender:")
print(df.groupby("gender")[["math score", "reading score", "writing score"]].mean())
print("\nAverage Scores by Test Preparation:")
print(df.groupby("test preparation course")[["math score", "reading score", "writing score"]].mean())


df.groupby("gender")[["math score", "reading score", "writing score"]].mean().plot(kind="bar")
plt.title("Average Scores by Gender")
plt.ylabel("Average Score")
plt.xticks(rotation=0)
plt.show()


df.groupby("test preparation course")[["math score", "reading score", "writing score"]].mean().plot(kind="bar")
plt.title("Average Scores by Test Preparation Course")
plt.ylabel("Average Score")
plt.xticks(rotation=0)
plt.show()


# Creating a target variable
df["average_score"] = (df["math score"] + df["reading score"] + df["writing score"]) / 3

print("\nFirst 5 rows with Average Score:")
print(df[["math score", "reading score", "writing score", "average_score"]].head())

df_encoded = pd.get_dummies(df, drop_first=True)

print("\nColumns after encoding:")
print(df_encoded.columns)

X = df_encoded.drop("average_score", axis=1)
y = df_encoded["average_score"]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)


from sklearn.metrics import mean_absolute_error, r2_score
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Evaluation:\nMAE: {mae:.2f}\nR2 Score: {r2:.2f}")


coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False)

print("\nFeature Coefficients:")
print(coefficients)