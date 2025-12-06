import torch
import torch.nn as nn
import numpy as np

# Load data
data = np.load("../data/air_voxels_temp.npy", allow_pickle=True).item()
coords = torch.tensor(data["coords"], dtype=torch.float32)
temps = torch.tensor(data["temp"], dtype=torch.float32).view(-1, 1)

# Simple feed-forward PINN
class HeatPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(3, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x)

model = HeatPINN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

print("Training PINN on heat data...")

for epoch in range(201):
    optimizer.zero_grad()
    predictions = model(coords)
    loss = loss_fn(predictions, temps)
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

torch.save(model.state_dict(), "../data/pinn_heat_model.pth")

print("Training Completed!")
print(f"Final Loss: {loss.item():.6f}")
