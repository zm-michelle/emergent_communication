"PopArt"
import numpy as np 
import torch


class ValueNorm:
    def __init__(self, eps=1e-5):

        self.mean = 0.0
        self.var = 1.0
        self.count = eps
        self.eps = eps

    def update(self, x):

        x = np.asarray(x, dtype=np.float64).ravel()
        batch_mean, batch_var, size = x.mean(), x.var(), x.size
        delta = batch_mean - self.mean
        total = self.count + size
        self.mean += delta * size / total
        self.var = (self.var * self.count + batch_var * size + delta**2 * self.count * size /total) / total
        self.count = total


    @property
    def std(self):

        return float(np.sqrt(self.var) + self.eps) 
    
    def normalize(self, x):

        return (x - self.mean) /self.std
    
    def denormalize(self, x):

        return x * self.std + self.mean
    
    def state_dict(self):

        return {"mean": self.mean, "var": self.var, "count":  self.count}
    
    def load_state_dict(self, d):

        self.mean, self.var, self.count = float(d["mean"]), float(d["var"]), float(d["count"])

def to_tensor(x, device):
    
    return torch.as_tensor(x, dtype=torch.float32, device=device)