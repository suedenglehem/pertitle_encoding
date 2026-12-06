#!/usr/bin/env python3
"""Shared MLP net + pickle-stable head wrapper for GOP-VMAF (train_mlp.py, allocate.py)."""
import numpy as np
import torch
import torch.nn as nn

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Net(nn.Module):
    def __init__(self, nin):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(nin, 128), nn.ReLU(),
                                   nn.Linear(128, 128), nn.ReLU())
        self.h_bits = nn.Linear(128, 1)
        self.h_vmaf = nn.Linear(128, 1)
        self.h_p05 = nn.Linear(128, 1)

    def forward(self, x):
        t = self.trunk(x)
        return self.h_bits(t).squeeze(-1), self.h_vmaf(t).squeeze(-1), self.h_p05(t).squeeze(-1)


class MLPHead:
    """pickle-able head with sklearn-style predict; references mlp.MLPHead."""

    def __init__(self, net, which, x_mu, x_sd, y_mu, y_sd):
        self.net = net.eval()
        self.which = which
        self.x_mu, self.x_sd, self.y_mu, self.y_sd = x_mu, x_sd, y_mu, y_sd

    def predict(self, X):
        x = torch.as_tensor((np.asarray(X, dtype=np.float32) - self.x_mu) / self.x_sd,
                            device=DEV)
        with torch.no_grad():
            outs = self.net(x)
            y = outs[self.which] * self.y_sd + self.y_mu
        return y.cpu().numpy()
