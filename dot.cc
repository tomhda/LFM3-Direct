#include <aie_api/aie.hpp>
extern "C" void dot(bfloat16 * __restrict x,bfloat16 * __restrict w,float * __restrict out){
  for(int j=0;j<4;j++){
    aie::accum<accfloat,32> sum=aie::zeros<accfloat,32>();
    for(int i=0;i<2048;i+=32) chess_prepare_for_pipelining {
      sum=aie::mac(sum,aie::load_v<32>(x+i),aie::load_v<32>(w+j*2048+i));
    }
    out[j]=aie::reduce_add(sum.to_vector<float>());
  }
}
