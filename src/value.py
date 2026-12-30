import math
from collections import defaultdict, deque

from graphviz import Digraph


class Value:
    def __init__(self, data, children=(), label="", op=""):
        self.data = data
        self.grad = 0.0
        self.prev = children
        self.label = label
        self.op = op
        self.backprop = lambda: None

    def __add__(self, other):
        y = other if isinstance(other, Value) else Value(other)
        out = Value(
            self.data + y.data,
            (self, y),
            label=f"{self.label}+{y.label}",
            op="+",
        )

        def backprop():
            self.grad += 1.0 * out.grad
            y.grad += 1.0 * out.grad

        out.backprop = backprop
        return out

    def __radd__(self, other):
        v = Value(other)

        return self.__add__(v)

    def __mul__(self, other):
        y = other if isinstance(other, Value) else Value(other)
        out = Value(
            self.data * y.data,
            (self, y),
            label=f"{self.label}･{y.label}",
            op="*",
        )

        def backprop():
            self.grad += y.data * out.grad
            y.grad += self.data * out.grad

        out.backprop = backprop
        return out

    def __rmul__(self, other):
        v = Value(other)

        return self.__mul__(v)

    def __sub__(self, other):
        y = other if isinstance(other, Value) else Value(other)
        out = Value(
            self.data - y.data, (self, y), label=f"{self.label}-{y.label}", op="-"
        )

        def backprop():
            self.grad += 1.0 * out.grad
            y.grad += -1.0 * out.grad

        out.backprop = backprop
        return out

    def __rsub__(self, other):
        y = Value(other)
        out = Value(y.data - self.data, (self, y), label=f"{self.label}-{y}", op="-")

        def backprop():
            self.grad += -1.0 * out.grad

        out.backprop = backprop
        return out

    def __pow__(self, other):
        assert isinstance(other, (float, int))

        out = Value(self.data**other, (self,), label=f"{self.label}**{other}", op="pow")

        def backprop():
            self.grad += other * (self.data ** (other - 1)) * out.grad

        out.backprop = backprop
        return out

    def __truediv__(self, other):
        denominator = other if isinstance(other, Value) else Value(other)
        v = denominator ** (-1)
        v.label = f"1/{denominator.label}"

        return self.__mul__(v)

    def __rtruediv__(self, other):
        numerator = Value(other)
        v = self ** (-1)
        v.label = f"1/{self.label}"

        return numerator * v

    def tanh(self):
        out = Value(
            math.tanh(self.data), (self,), label=f"tanh({self.label})", op="tanh"
        )

        def backprop():
            self.grad += (1 - out.data**2) * out.grad

        out.backprop = backprop
        return out

    def backpropagate(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for children in v.prev:
                    build_topo(children)
                topo.append(v)

        build_topo(self)

        for node in reversed(topo):
            node.backprop()

    def zero_grad(self):
        for p in self.prev:
            p.grad = 0
            p.zero_grad()

    def draw(self):
        g = Digraph(format="svg", graph_attr={"rankdir": "LR"})
        seen = set()

        def build(v):
            if v in seen:
                return
            seen.add(v)
            n = str(id(v))
            g.node(
                n,
                f"{{ {v.label} | data {v.data:.4f} | grad {v.grad:.4f} }}",
                shape="record",
            )
            if v.op:
                g.node(n + v.op, v.op, shape="circle")
                g.edge(n + v.op, n)
                for child in v.prev:
                    build(child)
                    g.edge(str(id(child)), n + v.op)

        build(self)
        return g

    def __repr__(self):
        return f"Value (data = {self.data}, grad = {self.grad})"
