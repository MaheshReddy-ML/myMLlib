#optimizer
import numpy as np

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {}
        self.v = {}

    def update(self, layer):
        if not hasattr(layer, "W"):
            return

        if layer not in self.m:
            self.m[layer] = [np.zeros_like(layer.W), np.zeros_like(layer.b)]
            self.v[layer] = [np.zeros_like(layer.W), np.zeros_like(layer.b)]

        self.t += 1

        dW, db = layer.dW, layer.db

        # momentum
        self.m[layer][0] = self.beta1 * self.m[layer][0] + (1 - self.beta1) * dW
        self.m[layer][1] = self.beta1 * self.m[layer][1] + (1 - self.beta1) * db

        # rms
        self.v[layer][0] = self.beta2 * self.v[layer][0] + (1 - self.beta2) * (dW ** 2)
        self.v[layer][1] = self.beta2 * self.v[layer][1] + (1 - self.beta2) * (db ** 2)

        # bias correction
        mW_hat = self.m[layer][0] / (1 - self.beta1 ** self.t)
        mb_hat = self.m[layer][1] / (1 - self.beta1 ** self.t)
        vW_hat = self.v[layer][0] / (1 - self.beta2 ** self.t)
        vb_hat = self.v[layer][1] / (1 - self.beta2 ** self.t)

        # update
        layer.W -= self.lr * mW_hat / (np.sqrt(vW_hat) + self.eps)
        layer.b -= self.lr * mb_hat / (np.sqrt(vb_hat) + self.eps)
