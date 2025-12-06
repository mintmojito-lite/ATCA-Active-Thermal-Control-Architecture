import numpy as np
import torch
import torch.nn as nn

# Load voxel temperature data
data = np.load("C:/ATCA/data/air_voxels_temp.npy", allow_pickle=True).item()

# Support both formats: either separate x,y,z arrays or a single 'coords' array
if "coords" in data:
    coords_np = np.array(data["coords"])
else:
    coords_np = np.vstack((data.get("x", []), data.get("y", []), data.get("z", []))).T

temps_np = data.get("temp", data.get("temps"))

coords = torch.tensor(coords_np, dtype=torch.float32)
temps = torch.tensor(temps_np, dtype=torch.float32).unsqueeze(1)

# Wind vector assumption (East direction)
wind = torch.tensor([1.0, 0.0, 0.2])  # Slight updraft

class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, x, w):
        inp = torch.cat([x, w.repeat(len(x),1)], dim=1)
        return self.net(inp)

model = PINN()
optim = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

print("Training airflow predictor...")

for epoch in range(500):
    pred = model(coords, wind)
    loss = loss_fn(pred, temps)

    optim.zero_grad()
    loss.backward()
    optim.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "C:/ATCA/data/pinn_airflow.pt")
print("Training complete!")
