import math
import random

class Value:
    def __init__(self, data, _children=(), _op = ''):
        self.data = data
        self._prev = _children
        self._op   = _op
        self._grad = 0.0

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        y = self.data + other.data
        return Value(y, (self, other), '+')
    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        y = self.data * other.data
        return Value(y, (self, other), '*')

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * (-1)

    def __sub__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        y = self.data - other.data
        return Value(y, (self, other), '-')

    def __rsub__(self, other):
        return (self - other)*(-1)

    def backward_step(self):
        if self._op == '+':
            self._prev[0]._grad += self._grad 
            self._prev[1]._grad += self._grad
        if self._op == '*':
            self._prev[0]._grad +=  self._grad * self._prev[1].data
            self._prev[1]._grad +=  self._grad * self._prev[0].data
        if self._op == '-':
            self._prev[0]._grad += self._grad 
            self._prev[1]._grad -= self._grad
        if self._op == 'tanh':
            self._prev[0]._grad += (1 - self.data * self.data) * self._grad

    def build_topo(self):
        topo = []
        visited = set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        return topo

    def backward(self):
        llist = self.build_topo()
        self._grad = 1.0
        for element in reversed (llist):
            element.backward_step()

    def tanh(self):
        num = (math.e**(self.data) - math.e**(-self.data))
        dom = (math.e**(self.data) + math.e**(-self.data))
        y = num/dom
        return Value(y, (self,), 'tanh')

class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
    def __call__(self, x):
        act = self.b
        for a, b in zip(self.w, x):
            act = act + a * b
            #y = sum (a * b, self.b)
        out = act.tanh()
        return out
    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for n in range(nout)]
        
    def __call__(self, x):
        outs = []
        for n in self.neurons:
            outs.append(n(x))
        if len(outs) == 1:
            return outs[0]
        return outs

    def parameters(self):
        params = []
        for n in self.neurons:
            params = params + n.parameters()
        return params
        
class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts            # MLP(1, [8, 1]) 时，sz = [1, 8, 1]
        self.layers = []
        for i in range(len(nouts)):   # 两层，i = 0, 1
            self.layers.append(Layer(sz[i], sz[i+1]))

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for n in self.layers:
            params = params + n.parameters()
        return params



