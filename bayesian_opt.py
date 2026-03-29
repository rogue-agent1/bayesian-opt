#!/usr/bin/env python3
"""Bayesian optimization with Gaussian process surrogate and EI acquisition."""
import sys, random, math

class GaussianKernel:
    def __init__(self, length_scale=1.0): self.ls = length_scale
    def __call__(self, x1, x2):
        return math.exp(-0.5*sum((a-b)**2 for a,b in zip(x1,x2))/self.ls**2)

class GaussianProcess:
    def __init__(self, kernel): self.kernel = kernel; self.X = []; self.y = []; self.noise = 1e-6
    def fit(self, X, y): self.X, self.y = X, y
    def predict(self, x):
        if not self.X: return 0.0, 1.0
        n = len(self.X); K = [[self.kernel(self.X[i],self.X[j])+(self.noise if i==j else 0) for j in range(n)] for i in range(n)]
        k_star = [self.kernel(x, xi) for xi in self.X]
        # Simple prediction (using diagonal approximation for speed)
        weights = [k/max(K[i][i],1e-10) for i,k in enumerate(k_star)]
        mu = sum(w*yi for w,yi in zip(weights, self.y))
        k_ss = self.kernel(x, x)
        var = max(0.001, k_ss - sum(w*k for w,k in zip(weights, k_star)))
        return mu, var

def expected_improvement(mu, sigma, best_y, xi=0.01):
    if sigma <= 0: return 0
    z = (mu - best_y - xi) / sigma
    cdf = 0.5*(1+math.erf(z/math.sqrt(2)))
    pdf = math.exp(-0.5*z**2)/math.sqrt(2*math.pi)
    return (mu - best_y - xi)*cdf + sigma*pdf

class BayesianOptimizer:
    def __init__(self, bounds, n_initial=5):
        self.bounds,self.n_init = bounds,n_initial
        self.gp = GaussianProcess(GaussianKernel(0.5))
        self.X, self.y = [], []
    def optimize(self, objective, n_iter=20):
        # Initial random samples
        for _ in range(self.n_init):
            x = [random.uniform(lo,hi) for lo,hi in self.bounds]
            self.X.append(x); self.y.append(objective(x))
        # Bayesian optimization loop
        for i in range(n_iter):
            self.gp.fit(self.X, self.y)
            best_y = max(self.y)
            # Find best acquisition point
            best_ei, best_x = -1, None
            for _ in range(100):
                x = [random.uniform(lo,hi) for lo,hi in self.bounds]
                mu, var = self.gp.predict(x)
                ei = expected_improvement(mu, math.sqrt(var), best_y)
                if ei > best_ei: best_ei, best_x = ei, x
            y_new = objective(best_x); self.X.append(best_x); self.y.append(y_new)
        best_idx = max(range(len(self.y)), key=lambda i: self.y[i])
        return self.X[best_idx], self.y[best_idx]

def main():
    random.seed(42)
    def branin(x):
        x1, x2 = x[0]*15-5, x[1]*15
        return -(((x2-5.1/(4*math.pi**2)*x1**2+5/math.pi*x1-6)**2 + 10*(1-1/(8*math.pi))*math.cos(x1)+10))
    opt = BayesianOptimizer([(0,1),(0,1)])
    best_x, best_y = opt.optimize(branin, n_iter=25)
    print(f"  Best x: ({best_x[0]:.4f}, {best_x[1]:.4f})")
    print(f"  Best y: {best_y:.4f}")
    print(f"  Total evaluations: {len(opt.y)}")

if __name__ == "__main__": main()
