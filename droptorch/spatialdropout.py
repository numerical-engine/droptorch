import torch
import torch.nn as nn
import torch.nn.functional as F
from droptorch.core import modelcore
import sys

class spatialdropout_base(modelcore):
    def mask_reshape(self, mask:torch.Tensor)->torch.Tensor:
        raise NotImplementedError
    
    def forward_train(self, x:torch.Tensor)->torch.Tensor:
        mask = self.mask_reshape(torch.bernoulli(self.keep_prob*torch.ones(*x.shape[:2], device = x.device)))
        return x*mask.numel()/mask.sum()

class spatialdropout1d(spatialdropout_base):
    def mask_reshape(self, mask:torch.Tensor)->torch.Tensor:
        return mask.view(*mask.shape, 1)

class spatialdropout2d(spatialdropout_base):
    def mask_reshape(self, mask:torch.Tensor)->torch.Tensor:
        return mask.view(*mask.shape, 1, 1)

class spatialdropout3d(spatialdropout_base):
    def mask_reshape(self, mask:torch.Tensor)->torch.Tensor:
        return mask.view(*mask.shape, 1, 1, 1)