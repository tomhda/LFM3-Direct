import numpy as np
from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.helpers.dialects.ext.scf import _for as loop

bf=lambda n: np.ndarray[(n,),np.dtype[bfloat16]]
fp=lambda n: np.ndarray[(n,),np.dtype[np.float32]]
P,C=ObjectFifoPort.Produce,ObjectFifoPort.Consume
with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def design():
        dot=external_func("dot",inputs=[bf(2048),bf(8192),fp(4)])
        s,t=tile(0,0),tile(0,2)
        x=object_fifo("x",s,t,1,bf(2048))
        w=object_fifo("w",s,t,2,bf(8192))
        y=object_fifo("y",t,s,2,fp(4))
        @core(t,"dot.o")
        def body():
            for _ in loop(0,0x7fffffff):
                a=x.acquire(C,1)
                for i in loop(512):
                    b=w.acquire(C,1)
                    d=y.acquire(P,1)
                    dot(a,b,d)
                    y.release(P,1)
                    w.release(C,1)
                x.release(C,1)
        @runtime_sequence(bf(2048),bf(4194304),fp(2048))
        def run(A,B,D):
            npu_dma_memcpy_nd(y,0,D,sizes=[1,1,1,2048])
            npu_dma_memcpy_nd(x,1,A,sizes=[1,1,1,2048])
            npu_dma_memcpy_nd(w,2,B,sizes=[1,1,1,4194304])
            dma_wait(y)
    print(ctx.module)
