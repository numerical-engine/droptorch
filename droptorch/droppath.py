import torch
import torch.nn as nn
from droptorch.core import modelcore
import sys

class droppath(modelcore):
    def forward_train(self, x:torch.Tensor)->torch.Tensor:
        shape = (x.shape[0],) + (1,)*(x.ndim - 1)

        mask = torch.bernoulli(self.keep_prob*torch.ones(shape, device = x.device))

        return x*mask*mask.numel()/mask.sum()