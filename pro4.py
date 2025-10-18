# car_predictor.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1️⃣ Sample dataset (you can replace this with real car data)
data = {
    'horsepower': [130, 250, 190, 300, 210, 220, 170, 160],
    'weight': [3500, 4000, 3200, 4500, 3600, 3700, 3300, 3100],
    'engine_size': [2.0, 3.5, 2.5, 4.0, 2.8, 3.0, 2.2, 2.0],
    'mpg': [30, 20, 25, 15, 28, 27, 32, 33]  # target variable
}

df = pd.DataFrame(data)

# 2️⃣ Preprocess data
X = df[['horsepower', 'weight', 'engine_size']].values
y = df['mpg'].values.reshape(-1, 1)

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# 3️⃣ Define Neural Network
class CarNet(nn.Module):
    def __init__(self):
        super(CarNet, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.layers(x)

model = CarNet()

# 4️⃣ Training setup
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 5️⃣ Training loop
epochs = 500
for epoch in range(epochs):
    inputs = torch.tensor(X_train, dtype=torch.float32)
    targets = torch.tensor(y_train, dtype=torch.float32)

    # Forward pass
    outputs = model(inputs)
    loss = criterion(outputs, targets)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

# 6️⃣ Prediction
with torch.no_grad():
    test_inputs = torch.tensor(X_test, dtype=torch.float32)
    predicted = model(test_inputs)
    predicted = scaler_y.inverse_transform(predicted.numpy())

print("\nPredicted MPG:", predicted.flatten())
print("Actual MPG:", scaler_y.inverse_transform(y_test).flatten())
