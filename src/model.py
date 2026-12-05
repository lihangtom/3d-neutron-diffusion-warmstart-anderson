"""Full-axial 3D Fourier neural operator with a direct, positive flux output."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class FourierBlock(nn.Module):
    def __init__(self,width,modes):
        super().__init__()
        self.modes = modes
        self.filters = nn.Parameter(torch.randn(width,2*modes[0],2*modes[1],modes[2],2)*0.12)
        self.mix = nn.Linear(width,width)
        self.local = nn.Conv3d(width,width,3,padding=1,groups=width)
        self.norm = nn.GroupNorm(4,width)

    def forward(self,x):
        z,y,k = self.modes
        value = x.float()
        spectrum = torch.fft.rfftn(value,dim=(-3,-2,-1))
        out = torch.zeros_like(spectrum)
        factors = torch.view_as_complex(self.filters.contiguous())
        for i,zs in enumerate((slice(0,z),slice(-z,None))):
            for j,ys in enumerate((slice(0,y),slice(-y,None))):
                out[:,:,zs,ys,:k] = spectrum[:,:,zs,ys,:k]*factors[:,i*z:(i+1)*z,j*y:(j+1)*y]
        response = torch.fft.irfftn(out,s=x.shape[-3:],dim=(-3,-2,-1))
        merged = self.local(x) + response
        mixed = self.mix(merged.movedim(1,-1)).movedim(-1,1)
        return x + 0.5*F.gelu(self.norm(mixed))


class InitFNO(nn.Module):
    def __init__(self,width=24,layers=3,modes=(8,8,8),global_basis=False):
        super().__init__()
        self.config = dict(width=width,layers=layers,modes=modes,global_basis=global_basis)
        self.register_buffer("center",torch.zeros(12))
        self.register_buffer("scale",torch.ones(12))
        z,y,x = torch.meshgrid(torch.linspace(0,1,24),torch.linspace(0,1,48),torch.linspace(0,1,48),indexing="ij")
        # The known geometric envelope is an input feature only. No computed base multiplies the prediction.
        coords = torch.stack((2*z-1,2*y-1,2*x-1,torch.sin(math.pi*z)*torch.sin(math.pi*y)*torch.sin(math.pi*x)))
        mask = torch.ones_like(z)
        for axis in range(3):
            mask.select(axis,0).zero_()
            mask.select(axis,-1).zero_()
        self.register_buffer("coords",coords[None],persistent=False)
        self.register_buffer("mask",mask[None,None],persistent=False)
        self.stem = nn.Conv3d(16,width,(3,4,4),stride=(1,2,2),padding=1)
        self.blocks = nn.Sequential(*(FourierBlock(width,modes) for _ in range(layers)))
        self.low_head = nn.Conv3d(width,8,1)
        self.fine_head = nn.Sequential(nn.Conv3d(24,16,1),nn.GELU(),nn.Conv3d(16,2,1))
        self.global_basis = global_basis
        if global_basis:
            # Fixed geometry sines enable dense coupling among low spatial modes
            # using small matrices. They are neither case modes nor online solves.
            from itertools import product
            positions = torch.linspace(0,1,24)
            zc,yc,xc = torch.meshgrid(positions,positions,positions,indexing="ij")
            low_sines = torch.stack([torch.sin(math.pi*a*zc)*torch.sin(math.pi*b*yc)*torch.sin(math.pi*c*xc)
                                     for a,b,c in product((1,2,3),repeat=3)])
            self.register_buffer("low_sines",low_sines.flatten(1),persistent=False)
            self.global_channel = nn.Conv3d(width,4,1)
            self.global_mix = nn.Sequential(nn.Linear(4*27,128),nn.GELU(),nn.Linear(128,27*2))
            nn.init.zeros_(self.global_mix[-1].weight)
            nn.init.zeros_(self.global_mix[-1].bias)

    @staticmethod
    def features(x):
        thermal = x[:,6:7] / x[:,3:4]
        removal = x[:,2:3]+x[:,4:5]
        coupling = x[:,4:5]/removal
        production = (x[:,5:6]+thermal*x[:,4:5])/removal
        return torch.cat((x,thermal,coupling,production),dim=1)

    def forward(self,x):
        material = (self.features(x)-self.center[None,:,None,None,None])/self.scale[None,:,None,None,None]
        fine = torch.cat((material,self.coords.expand(x.shape[0],-1,-1,-1,-1)),dim=1)
        hidden = self.blocks(self.stem(fine))
        low = self.low_head(hidden)
        low = F.interpolate(low,size=x.shape[-3:],mode="trilinear",align_corners=False)
        raw = self.fine_head(torch.cat((fine,low),dim=1))
        if self.global_basis:
            moment = self.global_channel(hidden).flatten(2) @ self.low_sines.T / self.low_sines.shape[-1]
            c = self.global_mix(moment.flatten(1)).reshape(-1,2,27)
            trend = (c @ self.low_sines).reshape(-1,2,24,24,24)
            raw = raw + F.interpolate(trend,size=x.shape[-3:],mode="trilinear",align_corners=True)
        value = F.softplus(raw.float())*self.mask
        return value/value.amax(dim=(1,2,3,4),keepdim=True).clamp_min(1e-24)


def load(path,device):
    bundle = torch.load(path,weights_only=True,map_location="cpu")
    model = InitFNO(**bundle["architecture"])
    model.load_state_dict(bundle["model"])
    return model.to(device).eval()
