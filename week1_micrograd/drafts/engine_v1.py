class Value:
    def __init__(self, data, _children=(), _op = ''):
        self.data = data
        self._prev = _children
        self._op   = _op
        self._grad = 0.0

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        y = self.data + other.data
        return Value(y, (self, other), '+')

    def __mul__(self, other):
        y = self.data * other.data
        return Value(y, (self, other), '*')

    def backward_step(self):
        if self._op == '+':
            self._prev[0]._grad += self._grad 
            self._prev[1]._grad += self._grad
        if self._op == '*':
            self._prev[0]._grad +=  self._grad * self._prev[1].data
            self._prev[1]._grad +=  self._grad * self._prev[0].data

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
        self.build_topo()
        self._grad = 1.0
        for ele in reversed(self.build_topo()):
            ele.backward_step()
    

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
e = a * b
d = e + c

print(d.backward())