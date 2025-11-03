import torch
import torch.nn as nn

class modelcore(nn.Module):
    def __init__(self, keep_prob:float = 0.5)->None:
        super().__init__()
        self.keep_prob = keep_prob
    
    def forward_train(self, x:torch.Tensor)->torch.Tensor:
        raise NotImplementedError

    def forward(self, x:torch.Tensor)->torch.Tensor:
        if not self.training or self.keep_prob == 1.0:
            return x
        else:
            return self.forward_train(x)