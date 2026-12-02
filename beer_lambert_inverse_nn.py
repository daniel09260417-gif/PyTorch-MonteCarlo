import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
np.random.seed(42)
d = 0.2
mu_a = np.linspace(1.0, 20.0, 200).reshape(200, 1)
T_clean = np.exp(-mu_a * d)
T_measured = T_clean + np.random.normal(0, 0.005, T_clean.shape)
X_tensor = torch.tensor(T_measured, dtype=torch.float32)
y_tensor = torch.tensor(mu_a, dtype=torch.float32)
torch.manual_seed(42)
model = nn.Sequential(
    nn.Linear(1, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.002)
for epoch in range(1000):
    optimizer.zero_grad()
    pred = model(X_tensor)
    loss = criterion(pred, y_tensor)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch + 1}/1000 -> MSE Loss = {loss.item():.4f}")
with torch.no_grad():
    mu_a_pred = model(torch.tensor(T_clean, dtype=torch.float32)).numpy()
plt.figure(figsize=(8, 5))
plt.scatter(T_measured, mu_a, s=15, alpha=0.5, label='Noisy Measured Data')
plt.plot(T_clean, mu_a_pred, 'r-', linewidth=2.5, label='Neural Network Prediction')
plt.xlabel('Measured Transmittance (T)')
plt.ylabel('Absorption Coefficient $\mu_a$ (cm$^{-1}$)')
plt.title('Biomedical Optics Inverse Problem: Predict $\mu_a$ from T')
plt.legend()
plt.grid(True)
plt.show()