"""Compile with NVIDIA NVRTC and launch on PyTorch's current CUDA stream."""
import ctypes as C
import os
from functools import lru_cache
from pathlib import Path
from runtime import torch

P, I, U, D = C.c_void_p, C.c_int, C.c_uint, C.c_double

def check(ret, title):
    if ret:
        raise RuntimeError(f"{title} failed with CUDA status {ret}")

def ptx():
    base=Path(os.environ["CUDA_PATH"])
    binpath=base/"bin"/"x64"
    dllctx=os.add_dll_directory(str(binpath))
    rtc=C.WinDLL(str(binpath/"nvrtc64_130_0.dll"))
    code=Path(__file__).with_name("pcg.cu").read_bytes()
    prog=P()
    check(rtc.nvrtcCreateProgram(C.byref(prog),code,b"pcg.cu",0,None,None),"create NVRTC program")
    arch=torch.cuda.get_device_capability()
    opts=[f"--gpu-architecture=compute_{arch[0]}{arch[1]}".encode(),b"--std=c++17",
          b"--fmad=false",f"--include-path={base/'include'}".encode(),f"--include-path={base/'include'/'cccl'}".encode()]
    ret=rtc.nvrtcCompileProgram(prog,len(opts),(C.c_char_p*len(opts))(*opts))
    if ret:
        sz=C.c_size_t()
        rtc.nvrtcGetProgramLogSize(prog,C.byref(sz))
        log=C.create_string_buffer(sz.value)
        rtc.nvrtcGetProgramLog(prog,log)
        raise RuntimeError(log.value.decode())
    size=C.c_size_t()
    check(rtc.nvrtcGetPTXSize(prog,C.byref(size)),"PTX size")
    data=C.create_string_buffer(size.value)
    check(rtc.nvrtcGetPTX(prog,data),"PTX")
    rtc.nvrtcDestroyProgram(C.byref(prog))
    dllctx.close()
    return data

class CudaKernel:
    def __init__(self):
        torch.empty(1,device="cuda")
        self.driver=C.WinDLL("nvcuda.dll")
        module=P()
        data=ptx()
        check(self.driver.cuModuleLoadData(C.byref(module),data),"load module")
        self.module=module
        self.fun={}
        for name in ("pcg","apply"):
            fun=P()
            check(self.driver.cuModuleGetFunction(C.byref(fun),module,name.encode()),"get function")
            self.fun[name]=fun
        n=I()
        check(self.driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(C.byref(n),self.fun["pcg"],256,C.c_size_t(0)),"occupancy")
        self.blocks=n.value*torch.cuda.get_device_properties(0).multi_processor_count
        self.cache={}

    def invoke(self,name,blocks,args):
        vals=[P(x.data_ptr()) if torch.is_tensor(x) else x for x in args]
        ptrs=(P*len(vals))(*(C.cast(C.pointer(x),P).value for x in vals))
        stream=P(torch.cuda.current_stream().cuda_stream)
        shared=C.c_uint(0)
        dims=(U(blocks),U(1),U(1),U(256),U(1),U(1),shared,stream,ptrs)
        if name=="pcg":
            ret=self.driver.cuLaunchCooperativeKernel(self.fun[name],*dims)
        else:
            ret=self.driver.cuLaunchKernel(self.fun[name],*dims,None)
        check(ret,"launch "+name)

    def apply(self,w,x):
        n=x.numel()
        y=torch.empty_like(x)
        self.invoke("apply",(n+255)//256,[w,x,y,I(n),I(x.shape[2]),I(x.shape[1])])
        return y

    def solve(self,w,b,x,tol):
        n=b.numel()
        blocks=min(self.blocks,(n+255)//256)
        if n not in self.cache:
            self.cache[n]=(torch.empty(3*n,device="cuda",dtype=b.dtype),
                torch.empty(3*blocks,device="cuda",dtype=b.dtype),
                torch.empty(1,device="cuda",dtype=torch.int32))
        work,tmp,count=self.cache[n]
        y=x.clone()
        self.invoke("pcg",blocks,[w,b,y,work,tmp,count,I(n),I(x.shape[2]),I(x.shape[1]),D(tol)])
        ncall=count.item()
        if ncall<1:
            raise RuntimeError("GPU PCG iteration cap")
        return y,ncall

@lru_cache(maxsize=1)
def kernel():
    return CudaKernel()

