import torch
import numpy as np
import random


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)



class Accumulator(object):
    def __init__(self,n):
        self.data=[0.0]*n
    
    def add(self,*args):
        self.data=[a+float(b) for a,b in zip(self.data,args)]
    
    def __getitem__(self,idx):
        return self.data[idx]
    

class Normlize(object):
    def __call__(self,x):
        return (x-0.5)*2