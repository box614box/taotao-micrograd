# learn_nn

从零学神经网络 → 强化学习 → 小鸭子机器人（Open Duck Mini）Sim2Real 的学习代码。

## 目录

| 文件夹 | 内容 |
|---|---|
| `week1_micrograd/` | 第 1 周：手写自动求导引擎 micrograd |
| `week2_pytorch/` | 第 2 周：用 PyTorch 重写 MLP 和训练循环 |

### week1_micrograd

| 文件 | 说明 |
|---|---|
| `pure_engine.py` | 引擎本体：`Value`（+ * - tanh、拓扑排序 backward）、`Neuron`、`Layer`、`MLP` |
| `fit_sin.py` | 用 `MLP(1, [8, 1])` 拟合 sin，带实时动态画图 |
| `torch_check.py` | 同一个神经元分别用 PyTorch 和自己的引擎算，对照输出和梯度 |
| `drafts/` | 引擎早期版本（v1：只有 + *；v2：加了减法、tanh 和测试） |

## 运行

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch matplotlib
python week1_micrograd/fit_sin.py
```
