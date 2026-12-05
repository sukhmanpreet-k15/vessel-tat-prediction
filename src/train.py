import pandas as pd
from features import make_features, get_X_y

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