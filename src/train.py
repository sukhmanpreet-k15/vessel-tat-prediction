import pandas as pd
from features import make_features, get_X_y
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
# 1. Load data
df = pd.read_csv("data/port_data.csv",
                 parse_dates=["arrival_time", "departure_time"])

# 2. Make the new features
df = make_features(df)

# 3. Split by time
train_df = df[df["arrival_time"] < "2024-10-01"]    # Jan-Sep
test_df  = df[df["arrival_time"] >= "2024-10-01"]   # Oct-Dec

# 4. Separate inputs (X) and answer (y)
X_train, y_train = get_X_y(train_df)
X_test,  y_test  = get_X_y(test_df)

print("Train rows:", len(train_df), " Test rows:", len(test_df))

#mmodels are trained on the training set and evaluated on the test set. The mean absolute error (MAE) is calculated for each model, and the best model is selected based on the lowest MAE. The agent's estimate is also evaluated as a baseline for comparison.
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = mean_absolute_error(y_test, pred)
    print(name, "MAE:", round(results[name], 2), "hours")

# the agent's guess is our baseline
agent_mae = mean_absolute_error(y_test, test_df["agent_estimate"])
print("Agent estimate MAE:", round(agent_mae, 2), "hours")

# pick the model with the lowest MAE
best_name = min(results, key=results.get)
best_model = models[best_name]
print("Best model:", best_name)
print("Better than agent by:",
      round((agent_mae - results[best_name]) / agent_mae * 100, 1), "%")