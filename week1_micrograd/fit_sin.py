from pure_engine import Neuron, Value, Value, MLP 
import random
import math
import matplotlib.pyplot as plt  

#xs = [-3, -2, -1, 0, 1, 2, 3]

#ys = [math.tanh(1.5 * x - 0.5)+ random.uniform(-0.1, 0.1) for x in xs]

xs = [i / 4 for i in range(-12, 13)]          # -3.0 到 3.0，间隔 0.25，共 25 个点
ys = [0.9 * math.sin(x) for x in xs]

#n = Neuron(1)

n = MLP(1, [8, 1])

steps = 3000

plt.ion()
for step in range(steps):

    preds = [n([x]) for x in xs]

    loss = sum ((p - y) * (p - y) for p, y in zip(preds, ys))

    for p in  n.parameters():
        p._grad = 0.0
    loss.backward()

    for p in n.parameters():
        p.data -= 0.05 * p._grad

    if step % 10 == 0:
        plt.cla()
        plt.scatter(xs, ys)
        dense = [i / 10 for i in range(-30, 31)]       # -3.0 到 3.0，间隔 0.1
        plt.plot(dense, [n([x]).data for x in dense])
        plt.title(f"step={step}, loss={loss.data:.4f}")
        plt.pause(0.2)

plt.ioff()  
plt.show()  

