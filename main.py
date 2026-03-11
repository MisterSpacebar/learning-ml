import plotly.express as px
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# K-nearest neighbors classification on the Iris dataset
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the Iris dataset ---
# The Iris dataset has 150 flower samples with 4 features each:
#   sepal length, sepal width, petal length, petal width
# Each sample belongs to one of 3 species:
#   0 = Setosa, 1 = Versicolor, 2 = Virginica
iris = load_iris()

# Put it in a DataFrame so we can explore it easily
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target

print("=== First 5 rows ===")
print(df.head())
print(f"\nDataset shape: {df.shape}")
print(f"Class distribution:\n{df['species'].value_counts().sort_index()}\n")

# Define features (X) and target (y)
# X = the 4 measurements we use to predict
# y = the species label we want to predict
X = iris.data
y = iris.target

# Split into training (80%) and testing (20%) sets ---
# We train on most of the data, then test on unseen data to check accuracy.
# random_state makes the split the same every time you run the script.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}\n")

# Create and train the KNN model
# n_neighbors=5 means look at the 5 nearest data points to decide.
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)  # "Training" = storing the data

# Make predictions on the test set
y_pred = knn.predict(X_test)

# Evaluate the model
# Accuracy = fraction of correct predictions
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2%}\n")

# Classification report: per-class precision, recall, and F1-score
#   Precision — of everything predicted as class X, how many truly were X?
#   Recall    — of all actual class X samples, how many did we catch?
#   F1-score  — balanced average of precision and recall
print("=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Confusion matrix: rows = actual, columns = predicted
# Numbers on the diagonal are correct; off-diagonal are mistakes.
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

# Visualise actual vs predicted labels
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='viridis', edgecolor='k', s=80)
axes[0].set_title("Actual Labels")
axes[0].set_xlabel(iris.feature_names[0])
axes[0].set_ylabel(iris.feature_names[1])

scatter = axes[1].scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap='viridis', edgecolor='k', s=80)
axes[1].set_title("KNN Predicted Labels")
axes[1].set_xlabel(iris.feature_names[0])
axes[1].set_ylabel(iris.feature_names[1])

handles, _ = scatter.legend_elements()
fig.legend(handles, iris.target_names, loc='lower center', ncol=3)
plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.show()

# linear regression
print("\n=== Linear Regression on Diabetes Dataset ===")
from sklearn.datasets import load_diabetes

diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")
rmse = mse ** 0.5
nrmse = rmse / (y.max() - y.min())
print(f"Normalized RMSE: {nrmse:.2%}")
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error: {mae:.2f}")
r2 = r2_score(y_test, y_pred)
print(f"R-squared Score: {r2:.2%}")

# ramdom forest regression
print("\n=== Random Forest Regression on California Housing Dataset ===")
from sklearn.datasets import fetch_california_housing

def evaluate_predictions(y_true, y_pred):
    metrics = []
    mse = mean_squared_error(y_true, y_pred)
    metrics.append(f"Mean Squared Error: {mse:.2f}")
    rmse = mse ** 0.5
    nrmse = rmse / (y_true.max() - y_true.min())
    metrics.append(f"Normalized RMSE: {nrmse:.2%}")
    mae = mean_absolute_error(y_true, y_pred)
    metrics.append(f"Mean Absolute Error: {mae:.2f}")
    r2 = r2_score(y_true, y_pred)
    metrics.append(f"R-squared Score: {r2:.2%}")

def perform_linear_regression(X, y):
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("\n--- Linear Regression ---")
    metrics = evaluate_predictions(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Mean Squared Error: {mse:.2f}")
    rmse = mse ** 0.5
    nrmse = rmse / (y.max() - y.min())
    print(f"Normalized RMSE: {nrmse:.2%}")
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Mean Absolute Error: {mae:.2f}")
    r2 = r2_score(y_test, y_pred)
    print(f"R-squared Score: {r2:.2%}")

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.6, label="Predictions")

    # Perfect-prediction line (y = x): where points would land if the model were perfect
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label="Perfect (y = x)")

    # Best-fit regression line through the scatter:
    # np.polyfit(x, y, 1) returns [slope, intercept] of the best straight line
    slope, intercept = np.polyfit(y_test, y_pred, 1)
    plt.plot([min_val, max_val],
             [slope * min_val + intercept, slope * max_val + intercept],
             'g-', label=f"Best fit (slope={slope:.2f})")

    plt.xlabel("Actual Prices in 100k USD")
    plt.ylabel("Predicted Prices in 100k USD")
    plt.title("Linear Regression: Actual vs Predicted Prices")
    plt.legend()
    plt.show()

def perform_random_forest_regression(X, y):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("\n--- Random Forest Regression ---")
    metrics = evaluate_predictions(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Mean Squared Error: {mse:.2f}")
    rmse = mse ** 0.5
    nrmse = rmse / (y.max() - y.min())
    print(f"Normalized RMSE: {nrmse:.2%}")
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Mean Absolute Error: {mae:.2f}")
    r2 = r2_score(y_test, y_pred)
    print(f"R-squared Score: {r2:.2%}")

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.6, label="Predictions")

    # Perfect-prediction line (y = x)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label="Perfect (y = x)")

    # Best-fit regression line
    slope, intercept = np.polyfit(y_test, y_pred, 1)
    plt.plot([min_val, max_val],
             [slope * min_val + intercept, slope * max_val + intercept],
             'g-', label=f"Best fit (slope={slope:.2f})")

    plt.xlabel("Actual Prices in 100k USD")
    plt.ylabel("Predicted Prices in 100k USD")
    plt.title("Random Forest Regression: Actual vs Predicted Prices")
    plt.legend()
    plt.show()


california = fetch_california_housing()
X = california.data
y = california.target
features = california.feature_names
print(X)
print(y)
print(features)

df = pd.DataFrame(X, columns=features)
df['Price'] = y
print(df.head())

#split data 75% for training, 25% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

results_linear_regression = perform_linear_regression(X, y)
print("linear regression metrics:")


results_random_forest = perform_random_forest_regression(X, y)
print("random forest regression metrics:")
