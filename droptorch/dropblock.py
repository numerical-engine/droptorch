import torch
import torch.nn as nn
import torch.nn.functional as F
from droptorch.core import modelcore


class dropblock_base(modelcore):
    def __init__(self, in_features:int, block_size:int, keep_prob:float = 0.5)->None:
        super().__init__(keep_prob)
        self.block_size = block_size
        self.in_features = in_features
    
    def max_pooling(self, inv_mask:torch.Tensor)->torch.Tensor:
        raise NotImplementedError

    def forward_train(self, x:torch.Tensor)->torch.Tensor:
        gamma = (1. - self.keep_prob)*(self.in_features**2)/(self.block_size**2)/((self.in_features - self.block_size + 1)**2)
        
        inv_mask = torch.bernoulli(gamma*torch.ones(x.shape[0], 1, *x.shape[2:], device = x.device))
        inv_mask = self.max_pooling(inv_mask)
        mask = 1. - inv_mask

        x = x*mask
        return x*mask.numel()/mask.sum()


class dropblock1d(dropblock_base):    
    def max_pooling(self, inv_mask:torch.Tensor)->torch.Tensor:
        inv_mask = F.max_pool1d(inv_mask, self.block_size, 1, padding = self.block_size//2)
        
        if self.block_size % 2 == 0:
            return inv_mask[:,:,:-1,:-1]
        else:
            return inv_mask

class dropblock2d(dropblock_base):    
    def max_pooling(self, inv_mask:torch.Tensor)->torch.Tensor:
        inv_mask = F.max_pool2d(inv_mask, self.block_size, 1, padding = self.block_size//2)
        
        if self.block_size % 2 == 0:
            return inv_mask[:,:,:-1,:-1]
        else:
            return inv_mask

class dropblock3d(dropblock_base):    
    def max_pooling(self, inv_mask:torch.Tensor)->torch.Tensor:
        inv_mask = F.max_pool3d(inv_mask, self.block_size, 1, padding = self.block_size//2)
        
        if self.block_size % 2 == 0:
            return inv_mask[:,:,:-1,:-1]
        else:
            return inv_mask