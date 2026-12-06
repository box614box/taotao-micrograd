import torch

a = torch.tensor([1.0, 2.0, 3.0])
print(a.shape)

M = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0],
                  [5.0, 6.0]])
print(M.shape)

print(a * 2)
print(torch.sin(a))

v = torch.tensor([[10.0],
                  [20.0]])
print(M @ v)