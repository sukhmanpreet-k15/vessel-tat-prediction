import pandas as pd

df = pd.read_csv(r"C:\Users\sukhm\OneDrive\Desktop\pydev\TAT_\port_data.csv")

# print(df.shape)
# print(df.head())
# print(df.info())
# print(df.isnull().sum())
# print(df.duplicated().sum())

df["arrival_time"] = pd.to_datetime(df["arrival_time"])
df["departure_time"] = pd.to_datetime(df["departure_time"])