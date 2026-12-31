"""One independent causal filter per angle and camera at 30 Hz."""
from collections import deque
from math import isfinite
from statistics import median


class AngleFilter:
    def __init__(self, alpha=0.55, hold=3):
        if not 0 < alpha <= 1 or hold < 0:
            raise ValueError('Invalid filter parameters')
        self.alpha, self.hold = alpha, hold
        self.window = deque(maxlen=3)
        self.gap = 0
        self.value = None

    def update(self, x):
        # Never pass a held value downstream as a measurement.
        if x is None or not isfinite(x) or not 0 <= x <= 180:
            self.gap += 1
            self.window.clear()
            if self.gap > self.hold:
                self.value = None
            return None, 'lost' if self.value is None else 'gap'
        recovered = self.gap > 0
        self.gap = 0
        self.window.append(x)
        z = median(self.window) if len(self.window)==3 else x
        if self.value is None:
            self.value = z
            return z, 'reset'
        # Follow sustained changes faster. A single reversal still uses the median.
        alpha = self.alpha
        if len(self.window)==3:
            a,b,c = self.window
            if (c-b)*(b-a)>0:
                weight = min(1.,abs(c-a)/5.)
                z += weight*(x-z)
                alpha += weight*(.9-alpha)
        self.value += alpha*(z-self.value)
        return self.value, 'resume' if recovered else 'ok'
