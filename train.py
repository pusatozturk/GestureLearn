import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/gestures.csv", header=None)

print(df.shape)
print(df[63].value_counts())
X = df.iloc[:, :63]
y = df.iloc[:, 63]

print(X.shape)
print(y.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)