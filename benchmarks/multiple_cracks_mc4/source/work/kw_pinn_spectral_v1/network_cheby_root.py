import torch
from torch import nn
from work.v24.network import patch_inputs

class ChebyLayer(nn.Module):

    def __init__(self,n,m,K):
        super().__init__();self.K=K;self.coefficients=nn.Parameter(torch.empty(n,m,K));self.bias=nn.Parameter(torch.zeros(m))
        nn.init.normal_(self.coefficients,std=(n*K)**-.5)
    def forward(self,x):
        z=torch.tanh(x)
        previous=torch.ones_like(z);current=z
        out=torch.matmul(current,self.coefficients[:,:,0])
        for k in range(2,self.K+1):
            previous,current=current,2*z*current-previous
            out=out+torch.matmul(current,self.coefficients[:,:,k-1])
        return out+self.bias

class RootCorrection(nn.Module):
    def __init__(self,geometry,scale,kind,seed=20261002):
        super().__init__();self.geometry=dict(geometry);self.scale=scale;self.kind=kind
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed);modules=[]
            for n,m in ((4,32),(32,32),(32,32)):
                if kind=='tanh':modules.extend((nn.Linear(n,m),nn.Tanh()))
                else:modules.append(ChebyLayer(n,m,int(kind[1:])))
            self.hidden=nn.Sequential(*modules);self.head=nn.Linear(32,2,bias=False)
            nn.init.zeros_(self.head.weight)
    def hidden_features(self,points):
        inputs,bump=patch_inputs(points,self.geometry)
        return self.hidden(inputs)*(self.scale*bump)[:,None]
    def forward(self,points):return self.head(self.hidden_features(points))
    def features(self,points,fixed=()):
        h=self.hidden_features(points);B=points.new_zeros((2*len(points),64));B[0::2,:32]=h;B[1::2,32:]=h
        if len(fixed):B[torch.as_tensor(fixed,dtype=torch.long,device=B.device)]=0
        return B
