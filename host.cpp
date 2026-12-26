#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <fstream>
#include <iostream>
#include <chrono>
#include <filesystem>
#include <array>
int main(int argc,char** argv) try {
    const std::string path=argc>1?argv[1]:"";
    xrt::device dev(0);
    xrt::xclbin bin(path+"dot.xclbin");
    auto id=dev.register_xclbin(bin);
    xrt::hw_context ctx(dev,id);
    xrt::kernel k(ctx,bin.get_kernels().at(0).get_name());
    using bo=xrt::bo;
    size_t n=std::filesystem::file_size(path+"inst.bin");
    bo instr(dev,n,bo::flags::cacheable,k.group_id(1));
    bo x(dev,4096,bo::flags::host_only,k.group_id(3));
    std::array<bo,3> w,y;
    auto load=[](bo& b,std::ifstream& in){
        if(!in.read(b.map<char*>(),b.size()))throw std::runtime_error("short input");
        b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    };
    std::ifstream ins(path+"inst.bin",std::ios::binary), data("data.bin",std::ios::binary);
    std::ofstream out("actual.bin",std::ios::binary);
    load(instr,ins);
    load(x,data);
    for(int i=0;i<3;i++){
        w[i]=bo(dev,8388608,bo::flags::host_only,k.group_id(4));
        y[i]=bo(dev,8192,bo::flags::host_only,k.group_id(5));
        load(w[i],data);
    }
    for(int rep=-5;rep<30;++rep){
        auto t=std::chrono::steady_clock::now();
        x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        for(int i=0;i<3;i++){
        auto r=k(3,instr,uint32_t(n/4),x,w[i],y[i]);
        if(r.wait(5000)!=ERT_CMD_STATE_COMPLETED)throw std::runtime_error("NPU execution failed");
        y[i].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        }
        if(rep>=0)std::cout<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()<<std::endl;
    }
    for(auto& b:y)if(!out.write(b.map<char*>(),b.size()))throw std::runtime_error("write failed");
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}

