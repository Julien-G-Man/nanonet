import numpy as np
from nanonet.autograd import Tensor


class Adam:
    """Adam Optimizer"""
    def __init__(self, params: list[Tensor], lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params
        self.lr, self.eps = lr, eps
        self.b1, self.b2  = b1, b2
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        
    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * p.grad
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (p.grad**2)
            # bias correction
            m_hat   = self.m[i] / (1 - self.b1 ** self.t)
            v_hat   = self.v[i] / (1 - self.b2 ** self.t)
            #parameter update
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
                
    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)
            
            
class SGD:
    """Stochastic Gradient Descent with Momentum"""
    def __init__(self, params: list[Tensor], lr=1e-3, momentum=0.0, weight_decay=0.0, nesterov=False):
        self.params = params
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov 
        self.lr = lr
        self.velocities = [np.zeros_like(p.data) for p in self.params]
        
    def step(self):
        """Calculares an exponentially decaying moving 
        average of past gradients before stepping"""
        
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            dp = p.grad.copy()
            
            # apply L2 Regularization (weight decay)
            if self.weight_decay != 0:
                dp += self.weight_decay * p.data
            
            # Apply momentum
            if self.momentum != 0:
                self.velocities[i] = self.momentum * self.velocities[i] + dp
                if self.nesterov:
                    dp = dp + self.momentum * self.velocities[i]
                else:
                    dp = self.velocities[i]
            p.data -= self.lr * dp

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)       
