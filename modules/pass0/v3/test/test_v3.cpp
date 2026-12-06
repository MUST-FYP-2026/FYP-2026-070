#include "g_cpu.h"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<float> load(const std::string& file,int w,int h) {
    std::ifstream in(file,std::ios::binary);
    if(!in) throw std::runtime_error("Cannot open "+file);
    std::vector<unsigned char> raw(size_t(w)*h);
    in.read(reinterpret_cast<char*>(raw.data()),raw.size());
    if(in.gcount()!=std::streamsize(raw.size())||in.peek()!=EOF)
        throw std::runtime_error("Unexpected raw size: "+file);
    std::vector<float> result(raw.size());
    for(size_t i=0;i<raw.size();++i) result[i]=raw[i]/255.0f;
    return result;
}

int main(int argc,char** argv) {
    if(argc!=2){std::cerr<<"Usage: test_v3 <raw-data-dir>\n";return 2;}
    try {
        GContext* context=g_create_bounded(1,1);
        if(!context) throw std::runtime_error("g_create_bounded failed");
        for(const auto& pair : {std::pair{"house",std::pair{100,45}},
                                std::pair{"palace",std::pair{84,47}},
                                std::pair{"road",std::pair{100,45}}}) {
            const std::string name=pair.first;
            const int w=pair.second.first,h=pair.second.second;
            auto a=load(std::string(argv[1])+"/"+name+"_01.raw",w,h);
            auto b=load(std::string(argv[1])+"/"+name+"_02.raw",w,h);
            GResult out{};
            int rc=g_estimate_bounded(context,a.data(),size_t(w)*sizeof(float),
                                      b.data(),size_t(w)*sizeof(float),w,h,&out);
            if(rc!=0){std::cerr<<name<<" error="<<g_last_error(context)<<"\n";g_destroy(context);return 1;}
            for(double v:out.matrix) if(!std::isfinite(v)){g_destroy(context);return 1;}
            std::cout<<std::fixed<<std::setprecision(6)<<name<<" rc="<<rc
                     <<" valid="<<out.valid<<" total_ms="<<out.total_ms<<" matrix=[";
            for(int i=0;i<6;++i) std::cout<<(i?",":"")<<out.matrix[i];
            std::cout<<"]\n";
        }
        g_destroy(context);
        return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
