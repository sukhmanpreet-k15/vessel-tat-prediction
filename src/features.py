import pandas as pd

def make_features(df):
    df = df.copy()

    df["crane_to_cargo"] = df["crane_count"] / df["cargo_volume"].replace(0, 1)
    df["truck_to_crane"] = df["truck_count"] / df["crane_count"].replace(0, 1)

    df = pd.get_dummies(df, columns=["ship_type"])
    return df


def get_X_y(df):
    # columns the model must not see
    drop_cols = ["ship_id", "berth_id", "arrival_time",
                 "departure_time", "agent_estimate", "tat_hours"]
    X = df.drop(columns=drop_cols)
    y = df["tat_hours"]
    return X, y


if __name__ == "__main__":
    df = pd.read_csv("data/port_data.csv",
                     parse_dates=["arrival_time", "departure_time"])
    df = make_features(df)
    df.to_csv("data/features.csv", index=False)

    X, y = get_X_y(df)
    print(X.columns.tolist())
    print(X.shape)