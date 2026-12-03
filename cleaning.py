import pandas as pd

df = pd.read_csv(r"C:\Users\sukhm\OneDrive\Desktop\pydev\TAT\port_data.csv")

print(df.shape)
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
