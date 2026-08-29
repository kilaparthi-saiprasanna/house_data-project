import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
df = pd.read_csv("house_data.csv")

print("Original Data:")
print(df)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistics:")
print(df.describe())
X = df[["Area", "Bedrooms"]]

y = df["Price"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()



model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("\nActual Prices:")
print(y_test.values)

print("\nPredicted Prices:")
print(y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\nMean Absolute Error:")
print(mae)

mse = mean_squared_error(y_test, y_pred)

print("\nMean Squared Error:")
print(mse)


r2 = r2_score(y_test, y_pred)

print("\nR2 Score:")
print(r2)

residuals = y_test - y_pred

print("\nResiduals:")
print(residuals)

plt.scatter(y_pred, residuals)

plt.axhline(y=0)

plt.xlabel("Predicted Price")
plt.ylabel("Residual")
plt.title("Residual Plot")

plt.show()