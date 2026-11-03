import numpy as np
import matplotlib.pyplot as plt

# Question 2
p = np.array([3, 5, 10, 20, 50, 100])
n = np.array([100, 5000, 100000])


def d(p, n):
    return (1 - (1 / 2) ** (1 / n)) ** (1 / p)


plt.plot(p, d(p, n[0]), "o-", color="blue", label=f"n = {n[0]}")
plt.plot(p, d(p, n[1]), "o-", color="red", label=f"n = {n[1]}")
plt.plot(p, d(p, n[2]), "o-", color="green", label=f"n = {n[2]}")

plt.ylim(0, 1)
plt.xlabel("p")
plt.ylabel("d(p,n)")
plt.legend(loc="lower right")
plt.show()

# Question 3

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier

# Load data
train_data = np.loadtxt("data/zip.train")
test_data = np.loadtxt("data/zip.test")

# Keep only digits 2 and 3.
train_data = train_data[np.isin(train_data[:, 0], [2, 3])]
test_data = test_data[np.isin(test_data[:, 0], [2, 3])]

# Separate the features and labels
X_train = train_data[:, 1:]
y_train = (train_data[:, 0] == 3).astype(int)
X_test = test_data[:, 1:]
y_test = (test_data[:, 0] == 3).astype(int)

# Fit linear regression
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

# Classify predictions using a 0.5 threshold
linear_train_pred = (linear_model.predict(X_train) >= 0.5).astype(int)
linear_test_pred = (linear_model.predict(X_test) >= 0.5).astype(int)

# Calculate errors
linear_train_error = np.mean(linear_train_pred != y_train)
linear_test_error = np.mean(linear_test_pred != y_test)

print(f"Linear regression: train error = {linear_train_error:.3f}, test error = {linear_test_error:.3f}")

# Values of k
k_values = [1, 3, 5, 7, 15]

# Store the errors
knn_train_errors = []
knn_test_errors = []

# Fit k-NN and calculate errors for each k
for k in k_values:
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_train, y_train)

    knn_train_pred = knn_model.predict(X_train)
    knn_test_pred = knn_model.predict(X_test)

    knn_train_errors.append(np.mean(knn_train_pred != y_train))
    knn_test_errors.append(np.mean(knn_test_pred != y_test))
    print(f"k = {k}: train error = {knn_train_errors[-1]:.3f}, test error = {knn_test_errors[-1]:.3f}")

# Plot k-NN errors
plt.plot(k_values, knn_train_errors, "o-", color="blue", label="k-NN train")
plt.plot(k_values, knn_test_errors, "o-", color="red", label="k-NN test")

# Add linear regression errors
plt.axhline(linear_train_error, color="blue", linestyle="--", label="Linear regression train")
plt.axhline(linear_test_error, color="red", linestyle="--", label="Linear regression test")
plt.xticks(k_values)
plt.xlabel("k")
plt.ylabel("Classification error")
plt.legend()
plt.show()

