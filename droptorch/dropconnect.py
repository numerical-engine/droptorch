import torch
import torch.nn as nn
import torch.nn.functional as F
from droptorch.core import modelcore

class dropconnect_base(modelcore):
    def __init__(self, layer)->None:
        super().__init__()
        self.layer = layer

    def get_mask(self)->tuple:
        mask_weight = torch.bernoulli(self.keep_prob*torch.ones(self.layer.weight.shape, device = self.layer.weight.device))
        mask_bias = torch.bernoulli(self.keep_prob*torch.ones(self.layer.bias.shape, device = self.layer.bias.device))

        return mask_weight, mask_bias
    
    def operate(self, x:torch.Tensor, W:torch.Tensor, b:torch.Tensor)->torch.Tensor:
        raise NotImplementedError
    
    def forward_train(self, x:torch.Tensor)->torch.Tensor:
        mask_weight, mask_bias = self.get_mask()
        weight = mask_weight*self.layer.weight
        bias = mask_bias*self.layer.bias

        x = self.operate(x, weight, bias)
        return x*(mask_weight.numel() + mask_bias.numel())/(mask_weight.sum() + mask_bias.sum())

class Linear_dropconnect(dropconnect_base):
    def __init__(self, in_features:int, out_features:int, bias:bool = True, device:str = None, dtype:any = None)->None:
        super().__init__(nn.Linear(in_features, out_features, bias, device, dtype))
    
    def operate(self, x:torch.Tensor, W:torch.Tensor, b:torch.Tensor)->torch.Tensor:
        return F.linear(x, W, b)

class Conv1d_dropconnect(dropconnect_base):
    def __init__(self, in_channels:int, out_channels:int, kernel_size:any, stride:any = 1, padding:any = 0, dilation:any = 1, groups:int = 1, bias:bool = True, padding_mode:str = "zeros", device:any = None, dtype:any = None)->None:
        super().__init__(nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode, device, dtype))
    
    def operate(self, x:torch.Tensor, W:torch.Tensor, b:torch.Tensor)->torch.Tensor:
        return F.conv1d(x, W, b, self.layer.stride, self.layer.padding, self.layer.dilation, self.layer.groups)

class Conv2d_dropconnect(dropconnect_base):
    def __init__(self, in_channels:int, out_channels:int, kernel_size:any, stride:any = 1, padding:any = 0, dilation:any = 1, groups:int = 1, bias:bool = True, padding_mode:str = "zeros", device:any = None, dtype:any = None)->None:
        super().__init__(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode, device, dtype))
    
    def operate(self, x:torch.Tensor, W:torch.Tensor, b:torch.Tensor)->torch.Tensor:
        return F.conv2d(x, W, b, self.layer.stride, self.layer.padding, self.layer.dilation, self.layer.groups)

class Conv3d_dropconnect(dropconnect_base):
    def __init__(self, in_channels:int, out_channels:int, kernel_size:any, stride:any = 1, padding:any = 0, dilation:any = 1, groups:int = 1, bias:bool = True, padding_mode:str = "zeros", device:any = None, dtype:any = None)->None:
        super().__init__(nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode, device, dtype))
    
    def operate(self, x:torch.Tensor, W:torch.Tensor, b:torch.Tensor)->torch.Tensor:
        return F.conv3d(x, W, b, self.layer.stride, self.layer.padding, self.layer.dilation, self.layer.groups)