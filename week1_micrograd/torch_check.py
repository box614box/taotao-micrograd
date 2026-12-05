import torch

# 和 micrograd 里那个神经元完全相同的数
x1 = torch.tensor(2.0, dtype=torch.double, requires_grad=True)
x2 = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
w1 = torch.tensor(-3.0, dtype=torch.double, requires_grad=True)
w2 = torch.tensor(1.0, dtype=torch.double, requires_grad=True)
b = torch.tensor(6.8813735870195432, dtype=torch.double, requires_grad=True)

n = x1 * w1 + x2 * w2 + b
o = torch.tanh(n)
o.backward()

print("PyTorch 输出:", o.item())
print("PyTorch 梯度: x1 =", x1.grad.item(), " w1 =", w1.grad.item(),
      " x2 =", x2.grad.item(), " w2 =", w2.grad.item())

# 用你自己的引擎再算一遍，放在一起对照
from pure_engine import Value

x1m = Value(2.0); x2m = Value(0.0)
w1m = Value(-3.0); w2m = Value(1.0)
bm = Value(6.8813735870195432)
om = (x1m * w1m + x2m * w2m + bm).tanh()
om.backward()

print("micrograd 输出:", om.data)
print("micrograd 梯度: x1 =", x1m._grad, " w1 =", w1m._grad,
      " x2 =", x2m._grad, " w2 =", w2m._grad)