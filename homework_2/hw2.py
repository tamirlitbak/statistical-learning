# Question 1

import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import train_test_split

# Load the data
X = np.loadtxt("competition_data/train_ratings_all.txt")
y = np.loadtxt("competition_data/train_y_rating.txt")

# Split the data
X_train, X_val, y_train, y_val = train_test_split(
    X, y, train_size=8000, test_size=2000, random_state=42
)

# Replace missing ratings using movie means from the training set
imputer = SimpleImputer(missing_values=0, strategy="mean")
X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)

quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
predictions = []

# Fit each quantile model and predict the validation ratings
for q in quantiles:
    model = QuantileRegressor(quantile=q, alpha=0, solver="highs")
    model.fit(X_train, y_train)
    predictions.append(model.predict(X_val))

# Each column contains the predictions of one model
predictions = np.column_stack(predictions)

# Calculate validation RMSE and average prediction for each model
rmse = np.sqrt(np.mean((y_val[:, None] - predictions) ** 2, axis=0))
average_predictions = np.mean(predictions, axis=0)

# Display the results in a table.
print(f"{'Quantile':>8} {'RMSE':>10} {'Average prediction':>20}")
for q, error, average in zip(quantiles, rmse, average_predictions):
    print(f"{q:8.2f} {error:10.4f} {average:20.4f}")

# Plot validation RMSE against the quantile.
plt.figure()
plt.plot(quantiles, rmse, "o-")
plt.xticks(quantiles)
plt.xlabel("Quantile")
plt.ylabel("Validation RMSE")
plt.show()

# Plot the average validation prediction against the quantile.
plt.figure()
plt.plot(quantiles, average_predictions, "o-")
plt.xticks(quantiles)
plt.xlabel("Quantile")
plt.ylabel("Average prediction")
plt.show()

# Select the same five validation observations for all models.
rng = np.random.default_rng(42)
indices = rng.choice(len(y_val), size=5, replace=False)

# Display the five predictions for each selected observation.
print(f"{'Validation row':>14}" + "".join(f"{q:>10.2f}" for q in quantiles))
for i in indices:
    print(f"{i:14d}" + "".join(f"{value:10.4f}" for value in predictions[i]))

# Each line shows one observation's predictions across the quantiles.
plt.figure()
for i in indices:
    plt.plot(quantiles, predictions[i], "o-", label=f"Row {i}")
plt.xticks(quantiles)
plt.xlabel("Quantile")
plt.ylabel("Predicted rating")
plt.legend()
plt.show()
