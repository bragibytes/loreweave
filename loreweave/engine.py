"""groknet.engine

A beautiful, minimal scalar autograd engine (in the spirit of micrograd).

This is the "how backpropagation actually works" version — every operation
builds a tiny computation graph of Value nodes, and .backward() walks it in
reverse topological order applying the chain rule.

Useful for deep understanding. Not used by the main CharMLP (which uses
explicit numpy backward for speed on the language modeling task).
"""

from __future__ import annotations

import math
from typing import Callable


class Value:
    """A scalar value that tracks its own gradient through arbitrary computation.
    
    Example:
        >>> a = Value(2.0, label='a')
        >>> b = Value(-3.0, label='b')
        >>> c = a * b + Value(1.0, label='bias'); c.label = 'c'
        >>> c.backward()
        >>> print(a.grad, b.grad)   # dc/da = -3, dc/db = 2
    """
    
    def __init__(self, data: float, _children: tuple[Value, ...] = (), 
                 _op: str = '', label: str = ''):
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Value] = set(_children)
        self._op = _op
        self.label = label
    
    # --- Arithmetic ---
    def __add__(self, other: Value | float | int) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out
    
    def __radd__(self, other): 
        return self + other
    
    def __sub__(self, other):
        return self + (-other)
    
    def __neg__(self):
        return self * -1
    
    def __mul__(self, other: Value | float | int) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out
    
    def __rmul__(self, other):
        return self * other
    
    def __pow__(self, other: float | int) -> Value:
        assert isinstance(other, (int, float)), "only float/int powers supported"
        out = Value(self.data ** other, (self,), f'**{other}')
        
        def _backward():
            self.grad += (other * self.data ** (other - 1)) * out.grad
        out._backward = _backward
        return out
    
    def __truediv__(self, other):
        return self * (other ** -1)
    
    # --- Non-linearities ---
    def tanh(self) -> Value:
        x = self.data
        t = math.tanh(x)
        out = Value(t, (self,), 'tanh')
        
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out
    
    def relu(self) -> Value:
        out = Value(max(0.0, self.data), (self,), 'ReLU')
        
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out
    
    def exp(self) -> Value:
        x = self.data
        e = math.exp(x)
        out = Value(e, (self,), 'exp')
        
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out
    
    def log(self) -> Value:
        out = Value(math.log(self.data + 1e-10), (self,), 'log')
        
        def _backward():
            self.grad += (1.0 / (self.data + 1e-10)) * out.grad
        out._backward = _backward
        return out
    
    # --- Graph traversal ---
    def backward(self):
        """Compute gradients for the entire graph rooted at this Value."""
        topo: list[Value] = []
        visited = set()
        
        def build(v: Value):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        
        build(self)
        
        self.grad = 1.0   # dL/dL = 1
        for node in reversed(topo):
            node._backward()
    
    # --- Niceties ---
    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
    
    def __float__(self):
        return self.data


# ------------------------------------------------------------------
# Tiny neural net building blocks using Value (micrograd style)
# ------------------------------------------------------------------

class Neuron:
    def __init__(self, nin: int, nonlin: bool = True):
        self.w = [Value(0.01 * (2 * __import__('random').random() - 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin
    
    def __call__(self, x: list[Value | float]) -> Value:
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act
    
    def parameters(self) -> list[Value]:
        return self.w + [self.b]


class Layer:
    def __init__(self, nin: int, nout: int, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]
    
    def __call__(self, x: list[Value | float]) -> list[Value]:
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
    
    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    """Multi-layer perceptron built on the Value autograd engine."""
    
    def __init__(self, nin: int, nouts: list[int]):
        sz = [nin] + nouts
        self.layers = []
        for i in range(len(nouts)):
            nonlin = i != len(nouts) - 1   # no nonlinearity on last layer
            self.layers.append(Layer(sz[i], sz[i+1], nonlin=nonlin))
    
    def __call__(self, x: list[Value | float]) -> list[Value] | Value:
        for layer in self.layers:
            x = layer(x)
        return x
    
    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]


if __name__ == "__main__":
    # Tiny demo: learn to compute something non-linear with pure autograd
    import random
    random.seed(42)
    
    # Toy problem: predict y = x0*2 + x1**2 - 0.5  (simple non-linear)
    xs = [[2.0, 3.0], [-1.0, 0.5], [0.0, 1.0], [3.0, -2.0]]
    ys = [2*2 + 3**2 - 0.5, 2*(-1) + 0.5**2 -0.5, 0 +1 -0.5, 6 +4 -0.5]  # 11.5, -2.25, 0.5, 9.5
    
    model = MLP(2, [4, 1])
    
    for k in range(80):
        # forward
        ypred = []
        for x in xs:
            out = model(x)
            ypred.append(out if isinstance(out, Value) else out[0])
        loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
        
        # backward
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        
        # SGD
        for p in model.parameters():
            p.data -= 0.05 * p.grad
        
        if k % 20 == 0:
            print(f"step {k:2d} | loss {loss.data:.4f}")
    
    print("\nFinal predictions vs targets:")
    for x, ygt in zip(xs, ys):
        out = model(x)
        yhat = out.data if isinstance(out, Value) else out[0].data
        print(f"  x={x} → {yhat:.3f} (target {ygt:.3f})")
    
    print("\nThis tiny autograd engine just trained a little neural net!")
