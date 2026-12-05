import math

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


a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
e = a * b
d = e + c

print(d.build_topo())
d.backward()

print(d._grad)
print(e._grad)
print(c._grad)
print(a._grad)
print(b._grad)

x = Value(3.0)
p = x * Value(2.0)
q = x * Value(5.0)
y = p + q
y.backward()
print(x._grad) 

x = Value(3.0)
print(x * 2)      # Value(data=6.0)
print(x + 1)      # Value(data=4.0)
print(2 * x)      # Value(data=6.0)
print(1 + x)      # Value(data=4.0)

y = 2 * x + 1
y.backward()
print(x._grad)    # 应该是多少？先自己算，再看结果

x = Value(3.0)
print(-x)        # Value(data=-3.0)
print(x - 1)     # Value(data=2.0)
print(5 - x)     # Value(data=2.0)

w = 10 - x * x
w.backward()
print(w)         # 应该是多少？
print(x._grad)   # 先手算 dw/dx 在 x=3 处的值

x = Value(3.0)
z = Value(5.0)
y = x - z
y.backward()
print(x._grad, z._grad)

x = Value(0.5)
y = x.tanh()
y.backward()
print(y)          # 应该是 Value(data=0.46211715726000974)
print(x._grad)    # 应该约等于 0.7864

# 用第一天的数值导数验证
h = 0.000001
print((math.tanh(0.5 + h) - math.tanh(0.5)) / h)   # 也应该约等于 0.7864

x1 = Value(2.0);  x2 = Value(0.0)
w1 = Value(-3.0); w2 = Value(1.0)
b  = Value(6.8813735870195432)
n = x1*w1 + x2*w2 + b
o = n.tanh()
o.backward()
print(o)                                  # 约 0.7071
print(x1._grad, w1._grad, x2._grad, w2._grad)
# 应该约等于 -1.5  1.0  0.5  0.0