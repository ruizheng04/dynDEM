"""Chebyshev layer shared by the two rod-wave benchmarks."""
import torch
from torch import nn

class ChebyLayer(nn.Module):
    def __init__(self,n,m,K):
        super().__init__();self.K=K;self.coefficients=nn.Parameter(torch.empty(n,m,K));self.bias=nn.Parameter(torch.zeros(m))
        nn.init.normal_(self.coefficients,std=(n*K)**-.5)
    def forward(self,x):
        z=torch.tanh(x);previous=torch.ones_like(z);current=z;terms=[current]
        for k in range(2,self.K+1):
            previous,current=current,2*z*current-previous;terms.append(current)
        return torch.einsum('nik,imk->nm',torch.stack(terms,dim=-1),self.coefficients)+self.bias

