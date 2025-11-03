import numpy as np

class Linear:
    def __init__(self, dropout:any, keep_prob_st:float, keep_prob_fn:float, total_epoch:int)->None:
        self.dropout = dropout
        self.dropout.keep_prob = keep_prob_st
        self.i = 0
        self.keep_prob_list = np.linspace(keep_prob_st, keep_prob_fn, total_epoch+1)
    
    def step(self)->None:
        self.i += 1
        self.dropout.keep_prob = self.keep_prob_list[self.i]