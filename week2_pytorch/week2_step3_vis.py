import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(1, 8)
        self.l2 = nn.Linear(8, 1)

    def forward(self, x):
        h1 = torch.tanh(self.l1(x))
        h2 = torch.tanh(self.l2(h1))
        return h2 
    
xs = torch.linspace(-3, 3, 25)
xs = xs.reshape(-1, 1)
ys = 0.9 * torch.sin(xs)

model = MLP()
pred = model(xs)

loss = ((pred-ys)**2).sum()

opt = optim.SGD(model.parameters(), lr = 0.25)

loss_fn = nn.MSELoss()

print(loss_fn)

plt.ion()
for step in range(3000):
    pred = model(xs)
    loss = loss_fn(pred, ys)
    opt.zero_grad()
    loss.backward()
    opt.step()

    if step % 10 == 0:
        plt.cla()
        plt.scatter(xs.numpy(), ys.numpy())
        plt.plot(xs.numpy(), pred.detach().numpy())
        plt.ylim(-1.2, 1.2)
        plt.title(f"step={step}, mse_loss={loss.item():.6f}")
        plt.pause(0.05)

plt.ioff()
plt.show()
    
print(loss)