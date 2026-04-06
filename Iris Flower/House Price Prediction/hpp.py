# Import libraries
import pandas as pd
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset (California housing dataset - replacement of Boston)
data = fetch_california_housing()

X = data.data
y = data.target

# Convert to DataFrame (optional)
df = pd.DataFrame(X, columns=data.feature_names)
df['Price'] = y

print(df.head())

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)

print("Mean Squared Error:", mse)