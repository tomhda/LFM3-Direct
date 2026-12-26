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
        tiles=[(tile(i,0),tile(i,2)) for i in range(8)]
        def column(col):
            s,t=tiles[col]
            x=object_fifo(f"x{col}",s,t,1,bf(2048))
            w=object_fifo(f"w{col}",s,t,2,bf(8192))
            y=object_fifo(f"y{col}",t,s,2,fp(4))
            @core(t,"dot.o")
            def body():
                for _ in loop(0,0x7fffffff):
                    a=x.acquire(C,1)
                    for i in loop(64):
                        b=w.acquire(C,1)
                        d=y.acquire(P,1)
                        dot(a,b,d)
                        y.release(P,1)
                        w.release(C,1)
                    x.release(C,1)
            return x,w,y
        streams=[column(i) for i in range(8)]
        @runtime_sequence(bf(2048),bf(4194304),fp(2048))
        def run(A,B,D):
            for i,(x,w,y) in enumerate(streams):
                npu_dma_memcpy_nd(y,0,D,offsets=[0,0,0,i*256],sizes=[1,1,1,256])
                npu_dma_memcpy_nd(x,1,A,sizes=[1,1,1,2048])
                npu_dma_memcpy_nd(w,2,B,offsets=[0,0,0,i*524288],sizes=[1,1,1,524288])
            for _,_,y in streams:
                dma_wait(y)
    print(ctx.module)

