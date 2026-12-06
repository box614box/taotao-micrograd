import torch
import matplotlib.pyplot as plt

#import math

xs = torch.linspace(-3, 3, 25)
xs = xs.reshape(-1, 1)

ys = 0.9 * torch.sin(xs)

print(xs.shape)
print(ys.shape)

w1 = torch.rand(1, 8)*2 - 1
w1.requires_grad_()
#w1 = torch.tensor(xxx)
b1 = torch.rand(8,) * 2 -1
b1.requires_grad_()

h = torch.tanh(xs @ w1 + b1)
print(h.shape)

w2 = torch.rand(8, 1)*2 - 1
w2.requires_grad_()
b2 = torch.rand(1,) * 2 -1
b2.requires_grad_()

h2 = torch.tanh(h @ w2 + b2) 
print(h2.shape)

params = [w1, w2, b1, b2]

loss = ((h2-ys)**2).sum()

print(loss)

# 1. 补充密集网格点并开启交互模式
dense = torch.linspace(-3, 3, 61).reshape(-1, 1)
plt.ion()

for step in range(3000):
    h = torch.tanh(xs @ w1 + b1)
    h2 = torch.tanh(h @ w2 + b2) 
    loss = ((h2-ys)**2).sum()

    for p in params:
        p.grad = None

    loss.backward()

    with torch.no_grad():
        w1 -= 0.01 * w1.grad
        w2 -= 0.01 * w2.grad
        b1 -= 0.01 * b1.grad
        b2 -= 0.01 * b2.grad
    if step % 10 == 0:
        plt.cla()
        plt.scatter(xs.numpy(), ys.numpy(), label="Ground Truth (25 pts)")
        with torch.no_grad():
            dense_h = torch.tanh(dense @ w1 + b1)
            dense_h2 = torch.tanh(dense_h @ w2 + b2)
            plt.plot(dense.numpy(), dense_h2.numpy(), color="tab:orange", label="MLP Prediction")
        plt.ylim(-1.2, 1.2)
        plt.title(f"step={step}, loss={loss.item():.4f}")
        plt.legend(loc="upper left")
        plt.pause(0.05)
        print(loss)

plt.ioff()
plt.show()

