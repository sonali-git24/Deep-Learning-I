import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
df = pd.read_csv("PetrolConsumption.csv")
print(df.head())
X = df.iloc[:, :-1]   # all columns except last
y = df.iloc[:, -1]    # target column
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = Sequential()

# Input + Hidden Layer
model.add(Dense(16, activation='relu', input_dim=X.shape[1]))

# Hidden Layer
model.add(Dense(8, activation='relu'))

# Output Layer (Regression → 1 neuron, no activation)
model.add(Dense(1))
model.compile(
    optimizer='adam',
    loss='mean_squared_error',
    metrics=['mae']
)
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=10,
    validation_split=0.2
)
loss, mae = model.evaluate(X_test, y_test)
print("Test Loss:", loss)
print("Test MAE:", mae)
y_pred = model.predict(X_test)

print("Predictions:\n", y_pred[:5])
print("Actual:\n", y_test.values[:5])