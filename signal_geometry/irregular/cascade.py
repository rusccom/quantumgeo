"""Rare coherent transfer in reverse order, with powers of epsilon factored out."""

import math

import numpy as np

from .search import damp, rotate

SWAP = np.array([[0., -1.], [1., 0.]])


class Cascade:
    def __init__(self, m, n, q, epsilon):
        self.m, self.n, self.q, self.epsilon = m, n, q, epsilon
        self.d, self.unit = 2**m, 2**m * 4**n + 1
        self.x = m + n
        self.size = self.x + 2*self.d + n + 2
        self.orders = [0] + [None] * (self.size - 1)
        self.effect = np.zeros((self.size, self.size))
        self.effect[0, 0] = 1
        self.raw = []

    def step(self, i, v, scaled):
        self.raw.append((np.array([i]), v.T[None]))
        damp(self.effect, i, self.q)
        rotate(self.effect, i, scaled)

    def swap(self, i, v):
        self.orders[i], self.orders[i+1] = self.orders[i+1], self.orders[i]
        self.step(i, v, v)

    def inject(self, i, target, weight=1.):
        source, old = self.orders[i:i+2]
        if source is None or target <= source or (old is not None and old < target):
            raise ArithmeticError("Incorrect amplitude order")
        power = self.epsilon**(target - source)
        sine = weight * power
        cosine = math.sqrt(1 - sine**2)
        ratio = 0. if old is None else self.epsilon**(old - target)
        v = np.array([[cosine, -sine], [sine, cosine]])
        scaled = np.array([[cosine, -sine * power * ratio], [weight, cosine * ratio]])
        self.step(i, v, scaled)
        self.orders[i+1] = target

    def bridge(self, j, leaf):
        gap = 2*self.d - j
        a = self.m + j.bit_count()
        tags = a + 5*self.n + gap + 1
        for i in range(self.x, self.x + gap):
            self.swap(i, SWAP)
        self.inject(self.x + gap, (self.x + 1)*self.unit - leaf, self.q**(2*a - tags))
        for i in reversed(range(self.x, self.x + gap)):
            self.swap(i, SWAP.T)

    def transmit(self, j, level, r):
        if level == self.n:
            self.bridge(j, r)
            return
        i = self.m + level
        child_base = j * 4**(level+1) + 4*r
        receive = self.n - level
        target = self.size - 1 - j - level
        for digit in range(4):
            self.inject(i, (i+1)*self.unit - child_base - digit)
            self.transmit(j, level+1, 4*r + digit)
            self.inject(target-1, (self.x + 1 + receive)*self.unit - r)

    def shift(self, j):
        left = self.x + 2*self.d - j + 1
        start = left - 1 - j
        if self.orders[start-1:start+1] != [None, None]:
            raise ArithmeticError("No two spare coordinates")
        for offset in (0, 1):
            for i in range(start-offset, left-1-offset):
                self.swap(i, SWAP)
        for offset in (1, 2):
            for i in range(left-offset, left+self.n-offset):
                self.swap(i, SWAP)

    def dispatch(self, level=0, prefix=0):
        if level == self.m:
            self.transmit(prefix, 0, 0)
            if prefix + 1 < self.d:
                self.shift(prefix)
            return
        for bit in (0, 1):
            j = 2*prefix + bit
            self.inject(level, (level+1)*self.unit - j)
            self.dispatch(level+1, j)

    def block(self):
        order = (self.x + 1 + self.n) * self.unit
        if self.orders[-self.d:] != [order] * self.d:
            raise ArithmeticError("Unequal output powers")
        return self.effect[::-1, ::-1][:self.d, :self.d]
