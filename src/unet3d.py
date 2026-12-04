"""Volumetric convolutional initial field with three scales of skip connections."""
from environment import torch
from torch import nn
from torch.nn import functional as F
from model import InitFNO

def block(cin,cout,depth=2):
    parts=[]
    for i in range(depth):
        parts.extend((nn.Conv3d(cin if i==0 else cout,cout,3,padding=1),
                      nn.GroupNorm(4,cout),nn.SiLU()))
    return nn.Sequential(*parts)

class UNet3DInit(nn.Module):
    """Shared 16-channel interface, full axial output, radial stem like InitFNO."""
    features=staticmethod(InitFNO.features)

    def __init__(self,widths=(12,24,40,60)):
        super().__init__()
        self.config={"widths":list(widths)}
        self.register_buffer("center",torch.zeros(12))
        self.register_buffer("scale",torch.ones(12))
        grid=InitFNO(width=4,layers=0)
        self.register_buffer("coords",grid.coords,persistent=False)
        self.register_buffer("mask",grid.mask,persistent=False)
        a,b,c,d=widths
        self.stem=nn.Conv3d(16,a,(3,4,4),stride=(1,2,2),padding=1)
        self.enc=nn.ModuleList((block(a,a,1),block(b,b),block(c,c),block(d,d)))
        self.down=nn.ModuleList(nn.Conv3d(i,j,2,stride=2) for i,j in zip(widths,widths[1:]))
        self.up=nn.ModuleList(nn.Conv3d(i,j,1) for i,j in zip((d,c,b),(c,b,a)))
        self.dec=nn.ModuleList((block(2*c,c),block(2*b,b),block(2*a,a,1)))
        self.low_head=nn.Conv3d(a,8,1)
        self.fine_head=nn.Sequential(nn.Conv3d(24,16,1),nn.GELU(),nn.Conv3d(16,2,1))

    def forward(self,x):
        normalized=(self.features(x)-self.center[None,:,None,None,None])/self.scale[None,:,None,None,None]
        fine=torch.cat((normalized,self.coords.expand(x.shape[0],-1,-1,-1,-1)),dim=1)
        state=self.enc[0](self.stem(fine))
        skips=[]
        for down,enc in zip(self.down,self.enc[1:]):
            skips.append(state)
            state=enc(down(state))
        for up,dec,skip in zip(self.up,self.dec,reversed(skips)):
            state=F.interpolate(up(state),size=skip.shape[-3:],mode="trilinear",align_corners=False)
            state=dec(torch.cat((state,skip),dim=1))
        low=F.interpolate(self.low_head(state),size=x.shape[-3:],mode="trilinear",align_corners=False)
        phi=F.softplus(self.fine_head(torch.cat((fine,low),dim=1)).float())*self.mask
        return phi/phi.amax(dim=(1,2,3,4),keepdim=True).clamp_min(1e-24)

def load_unet(path,device):
    weights=torch.load(path,map_location="cpu",weights_only=True)
    model=UNet3DInit(**weights["architecture"])
    model.load_state_dict(weights["model"])
    return model.to(device).eval()

