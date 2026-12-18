#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "quantized.hpp"
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
namespace p=strata::poly;
int main(){
    int bad=0; g::Stream s;ck(g::stream_create(&s));
    // Explicit MSL 3.1 compile gate: flash_mma.metal must compile cleanly without Metal 4 / MPP.
    {
        NS::AutoreleasePool* pool=NS::AutoreleasePool::alloc()->init();
        std::ifstream f(STRATA_POLY_FLASH_MMA_SOURCE);
        if(!f){ std::fprintf(stderr,"FAIL cannot read %s\n",STRATA_POLY_FLASH_MMA_SOURCE); ++bad; }
        else {
            const std::string src{std::istreambuf_iterator<char>(f),{}};
            MTL::Device* dev=g::metal::device();
            MTL::CompileOptions* co=MTL::CompileOptions::alloc()->init();
            co->setLanguageVersion(MTL::LanguageVersion3_1);
            co->setMathMode(MTL::MathModeSafe);
            NS::Error* err=nullptr;
            MTL::Library* lib=dev->newLibrary(NS::String::string(src.c_str(),NS::UTF8StringEncoding),co,&err);
            co->release();
            if(!lib){
                std::fprintf(stderr,"FAIL flash_mma.metal MSL 3.1 compile: %s\n",err?err->localizedDescription()->utf8String():"unknown");
                ++bad;
            } else {
                for(const char* fn:{"poly_flash_64_mma_0","poly_flash_64_mma_1","poly_flash_128_mma_0","poly_flash_128_mma_1",
                                    "poly_flash_256_mma_0","poly_flash_256_mma_1"}){
                    MTL::Function* k=lib->newFunction(NS::String::string(fn,NS::UTF8StringEncoding));
                    if(!k){ std::fprintf(stderr,"FAIL flash_mma.metal missing kernel %s\n",fn); ++bad; }
                    else k->release();
                }
                std::printf("flash_mma.metal MSL 3.1 compile gate: OK\n");
                lib->release();
            }
        }
        pool->release();
        const char* be=p::metal_detail::metal_flash_backend_name();
        const char* no_mpp=std::getenv("STRATA_METAL_FLASH_NO_MPP");
        std::printf("metal_flash_backend_name=%s (STRATA_METAL_FLASH_NO_MPP=%s)\n",be,no_mpp?no_mpp:"unset");
        if(no_mpp && std::strcmp(no_mpp,"1")==0 && std::strcmp(be,"metal3-mma")!=0){
            std::fprintf(stderr,"FAIL expected metal3-mma with STRATA_METAL_FLASH_NO_MPP=1, got %s\n",be);
            ++bad;
        }
    }
    // One attend() call against a CPU reference over the cache as store wrote it: `total` rows, the last `rows` of
    // them the call's tokens.  recorded: captured, with the position on the card and the launch sized for `room` rows.
    // batch: attend_batch() instead, whose products take the queries and the weights in fp16 (flash.metal): the
    // reference takes the queries rounded so, and the weights' rounding is within the looser bound.
    auto attention=[&](int dim,bool quant,int window,int ring,bool whole,int heads,int kv,int rows,int total,
                       bool recorded,int room,bool batch=false){
        const int pos=total-rows,n=kv*dim;
        auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
        Buffer dk(keys),dv(vals),dq(query),kcache(size_t(total)*n*2),vcache(size_t(total)*n*2),kscale(size_t(total)*n/32*2),
               vscale(size_t(total)*n/32*2),out(size_t(rows)*heads*dim*4),at(8);
        long long position=0;at.put(&position,8);
        if(quant){p::store_q8_at(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,at.as<long long>(),total,0,s);p::store_q8_at(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,at.as<long long>(),total,0,s);}
        else {p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);p::store_f16_at(dv.as(),vcache.as<uint16_t>(),n,at.as<long long>(),total,0,s);}
        ck(g::stream_synchronize(s));
        // Independent CPU decoding of what store wrote, checked against FP16/Q8 rounding.
        auto decode=[&](Buffer& c,Buffer& scale,const std::vector<float>& original){
            auto half=c.read<_Float16>(size_t(total)*n);auto codes=c.read<int8_t>(size_t(total)*n);auto scales=scale.read<_Float16>(size_t(total)*n/32);
            std::vector<float> result(size_t(total)*n);
            for(int i=0;i<total*n;++i){
                if(!quant){bad+=float(half[i])!=float(_Float16(original[i]));result[i]=float(half[i]);}
                else {float mx=0;for(int j=i/32*32;j<i/32*32+32;++j)mx=std::max(mx,std::abs(original[j]));float d=mx/127;
                    bad+=codes[i]!=int(std::round(original[i]/d));bad+=float(scales[i/32])!=float(_Float16(d));result[i]=codes[i]*float(scales[i/32]);}
            }return result;
        };
        auto k=decode(kcache,kscale,keys),v=decode(vcache,vscale,vals);
        auto qr=query;if(batch)for(auto& x:qr)x=float(_Float16(x));
        if(batch&&quant){for(auto& x:k)x=float(_Float16(x));for(auto& x:v)x=float(_Float16(x));}
        // Ring reads are tested against explicitly wrapped physical cache indices.
        std::vector<float> ref(size_t(rows)*heads*dim);
        for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
            int lo=window?std::max(0,pos+t-window+1):0,hi=whole?total-1:pos+t;
            std::vector<double> scores;double mx=-1e100;
            for(int j=lo;j<=hi;++j){int off=((ring?j%ring:j)*kv+h/(heads/kv))*dim;double dot=0;for(int d=0;d<dim;++d)dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];scores.push_back(dot*.125);mx=std::max(mx,dot*.125);}
            double denom=0;for(auto& a:scores){a=std::exp(a-mx);denom+=a;}
            for(int d=0;d<dim;++d){double sum=0;for(int j=lo;j<=hi;++j)sum+=scores[j-lo]*v[((ring?j%ring:j)*kv+h/(heads/kv))*dim+d];ref[(t*heads+h)*dim+d]=sum/denom;}
        }
        p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,kscale.as<uint16_t>()},vq{quant?vcache.as<int8_t>():nullptr,vscale.as<uint16_t>()};
        if(batch){
            g::metal::set_optimize(true);
            p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,0,nullptr,out.as(),dim,heads,kv,.125f,s,window,ring,whole,kq,vq);
            ck(g::stream_synchronize(s));
            g::metal::set_optimize(false);
        } else if(recorded){
            position=pos;at.put(&position,8);
            ck(g::begin_capture(s));p::attend(dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),0,rows,nullptr,2,out.as(),dim,heads,kv,.125f,s,window,ring,whole,at.as<long long>(),room,0,kq,vq);
            g::Graph graph;ck(g::end_capture(s,&graph));g::GraphExec exec;ck(g::graph_instantiate(&exec,graph));ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
            g::graph_exec_destroy(exec);g::graph_destroy(graph);
        } else {
            p::attend(dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,2,out.as(),dim,heads,kv,.125f,s,window,ring,whole,nullptr,0,0,kq,vq);
            ck(g::stream_synchronize(s));
        }
        char label[96];
        std::snprintf(label,sizeof label,"%s dim %d%s window %d%s, %d keys%s",batch?"attend_batch":"attention",dim,quant?" q8":"",window,whole?" whole":"",total,recorded?" recorded":"");
        bad+=compare(out.read(size_t(rows)*heads*dim),ref,label,batch?2e-3f:3e-5f);
    };
    for(int dim:{32,64,128})for(bool quant:{false,true})for(int window:{0,7})for(bool whole:{false,true})
        attention(dim,quant,window,window?11:0,whole,4,2,3,19,true,19);
    // Long contexts, whose keys a call splits among up to 16 SIMD groups (attend() picks them from the keys)
    for(int dim:{64,128,256})for(bool quant:{false,true})for(int window:{0,700})for(bool recorded:{false,true})
        attention(dim,quant,window,window?1024:0,false,8,2,3,2600,recorded,4096);
    // 300 keys: a recorded launch has 16 SIMD groups and gives keys to 3 of them, a direct one has 2
    for(int dim:{128,256})for(bool quant:{false,true})for(bool recorded:{false,true})
        attention(dim,quant,0,0,false,8,2,3,300,recorded,4096);
    // A prompt batch: 70 tokens (16 a threadgroup, the last 6 alone) after 2,530 keys, and 40 from the first row
    for(int dim:{64,128,256})for(bool quant:{false,true})for(int window:{0,700})for(bool whole:{false,true}){
        attention(dim,quant,window,window?1024:0,whole,8,2,70,2600,false,0,true);
        attention(dim,quant,window?7:0,window?11:0,whole,8,2,40,40,false,0,true);
    }
    // Per-head RMS, NeoX pairs, frequencies, image axes, and an in-place output.
    for(bool axes:{false,true}){
        int dim=64,heads=2,rows=3,rot=32;auto x=values(dim*heads*rows),w=values(dim,.2f);for(auto& v:w)v+=1;
        std::vector<float> freq(rot/2,1.3f),ref(x.size());std::vector<int32_t> axis={3,2,1,4,2,2,5,3,2};
        Buffer dx(x),dw(w),df(freq),da(axis.size()*4);da.put(axis.data(),axis.size()*4);
        for(int h=0;h<heads*rows;++h){double ss=0;for(int i=0;i<dim;++i)ss+=double(x[h*dim+i])*x[h*dim+i];double inv=1/std::sqrt(ss/dim+1e-5);
            for(int i=0;i<dim;++i){double value=x[h*dim+i]*inv*w[i];if(i<rot){int j=i%(rot/2);double theta=(axes?axis[(h/heads)*3+(j%6)%3]:7+h/heads)*std::pow(.91,j)/freq[j];double a=x[h*dim+j]*inv*w[j],b=x[h*dim+j+rot/2]*inv*w[j+rot/2];value=i<rot/2?a*std::cos(theta)-b*std::sin(theta):a*std::sin(theta)+b*std::cos(theta);}ref[h*dim+i]=value;}}
        p::head_norm_rope(dx.as(),dim,dw.as(),dx.as(),dim,heads,rot,.91f,7,rows,1e-5f,s,df.as(),axes?da.as<int32_t>():nullptr,6);ck(g::stream_synchronize(s));bad+=compare(dx.read(x.size()),ref,"rope");
    }
    // GQA grouping per=3,4,8 for both attend() and attend_batch()
    for(int per:{3,4,8})for(bool quant:{false,true})for(bool batch:{false,true}){
        attention(128,quant,700,1024,false,per*2,2,batch?40:3,1200,false,0,batch);
    }
    // D=256 attend_batch (poly_flash_256_mma): per=1,3,8 with non-power-of-two rows=37, FP16/Q8_0, window & whole
    for(int per:{1,3,8})for(bool quant:{false,true})for(int window:{0,70})for(bool whole:{false,true}){
        attention(256,quant,window,window?96:0,whole,per*2,2,37,160,false,0,true);
        attention(256,quant,window?7:0,window?11:0,whole,per*2,2,37,37,false,0,true);
    }
    // D=64/128/256 attend_batch odd row counts (1, 7, 17, 33) + large per (12, 20) + window/ring/whole
    for(int dim:{64,128,256})for(bool quant:{false,true})for(int rows:{1,7,17,33})for(bool whole:{false,true}){
        attention(dim,quant,0,0,whole,8,2,rows,rows+75,false,0,true);
        attention(dim,quant,19,24,whole,8,2,rows,rows+35,false,0,true);
    }
    for(int dim:{64,128})for(int per:{1,3,8,12,20})for(bool quant:{false,true})for(bool whole:{false,true}){
        attention(dim,quant,37,48,whole,per*2,2,17,110,false,0,true);
    }
    // D=64/128/256 attend_batch with non-null ml_out (vs CPU ref) + multi-chunk merge_attn_piece
    {
        auto test_ml=[&](int dim,int heads,int kv,int rows,int total,bool quant,bool whole){
            const int pos=total-rows,n=kv*dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
            Buffer dk(keys),dv(vals),dq(query),kcache(size_t(total)*n*2),vcache(size_t(total)*n*2),
                   kscale(size_t(total)*n/32*2),vscale(size_t(total)*n/32*2),
                   out(size_t(rows)*heads*dim*4),ml(size_t(rows)*heads*8),at(8);
            long long z=0;at.put(&z,8);
            if(quant){p::store_q8_at(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,at.as<long long>(),total,0,s);
                      p::store_q8_at(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,at.as<long long>(),total,0,s);}
            else {p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);
                  p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,total,s);}
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                std::vector<float> r(size_t(total)*n);
                for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                return r;
            };
            auto k=decode(kcache,kscale),v=decode(vcache,vscale),qr=query;
            for(auto& x:qr) x=float(_Float16(x));
            std::vector<float> ref_out(size_t(rows)*heads*dim),ref_ml(size_t(rows)*heads*2);
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                int hi=whole?total-1:pos+t;
                std::vector<double> sc;double mx=-1e100;
                for(int j=0;j<=hi;++j){
                    int off=(j*kv+h/(heads/kv))*dim;double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];
                    sc.push_back(dot*.125);mx=std::max(mx,dot*.125);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                ref_ml[2*(t*heads+h)]=float(mx);ref_ml[2*(t*heads+h)+1]=float(denom);
                for(int d=0;d<dim;++d){
                    double sum=0;for(int j=0;j<=hi;++j) sum+=sc[j]*v[(j*kv+h/(heads/kv))*dim+d];
                    ref_out[(t*heads+h)*dim+d]=float(sum/denom);
                }
            }
            p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,kscale.as<uint16_t>()},
                    vq{quant?vcache.as<int8_t>():nullptr,vscale.as<uint16_t>()};
            g::metal::set_optimize(true);
            p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,0,nullptr,
                            out.as(),dim,heads,kv,.125f,s,0,0,whole,kq,vq,nullptr,nullptr,0,nullptr,ml.as());
            ck(g::stream_synchronize(s));
            g::metal::set_optimize(false);
            char lbl[128];
            std::snprintf(lbl,sizeof lbl,"flash%d_ml per=%d%s%s rows=%d total=%d",dim,heads/kv,quant?" q8":"",whole?" whole":"",rows,total);
            bad+=compare(out.read(ref_out.size()),ref_out,lbl,2e-3f);
            auto got_ml=ml.read(ref_ml.size());
            float max_m=0,max_l_rel=0;
            for(size_t i=0;i<size_t(rows)*heads;++i){
                max_m=std::max(max_m,std::abs(got_ml[2*i]-ref_ml[2*i]));
                max_l_rel=std::max(max_l_rel,std::abs(got_ml[2*i+1]-ref_ml[2*i+1])/std::max(1e-6f,std::abs(ref_ml[2*i+1])));
            }
            if(max_m>5e-3f||max_l_rel>5e-3f){
                std::fprintf(stderr,"FAIL %s ml: max_m=%.6g max_l_rel=%.6g\n",lbl,max_m,max_l_rel);
                ++bad;
            }
        };
        for(int dim:{64,128,256})for(int per:{3,8})for(bool quant:{false,true})for(bool whole:{false,true}){
            test_ml(dim,per*2,2,37,160,quant,whole);
            test_ml(dim,per*2,2,17,17,quant,whole);
        }
        // Multi-chunk online softmax (simulating attn_basinkv_exact): 3 chunks [0,128), [128,256), [256,317)
        for(int dim:{64,128,256})for(bool quant:{false,true}){
            const int heads=16,kv=2,rows=37,total=317,pos=total-rows,n=kv*dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
            Buffer dq(query),acc_out(size_t(rows)*heads*dim*4),acc_ml(size_t(rows)*heads*8),
                   part_out(size_t(rows)*heads*dim*4),piece_ml(size_t(rows)*heads*8);
            // Build full decoded reference
            Buffer dk_all(keys),dv_all(vals),kc_all(size_t(total)*n*2),vc_all(size_t(total)*n*2),
                   ks_all(size_t(total)*n/32*2),vs_all(size_t(total)*n/32*2),at(8);
            long long z=0;at.put(&z,8);
            if(quant){p::store_q8_at(dk_all.as(),kc_all.as<int8_t>(),ks_all.as<uint16_t>(),n,at.as<long long>(),total,0,s);
                      p::store_q8_at(dv_all.as(),vc_all.as<int8_t>(),vs_all.as<uint16_t>(),n,at.as<long long>(),total,0,s);}
            else {p::store_f16(dk_all.as(),kc_all.as<uint16_t>(),n,0,total,s);
                  p::store_f16(dv_all.as(),vc_all.as<uint16_t>(),n,0,total,s);}
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                std::vector<float> r(size_t(total)*n);
                for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                return r;
            };
            auto k=decode(kc_all,ks_all),v=decode(vc_all,vs_all),qr=query;
            for(auto& x:qr) x=float(_Float16(x));
            std::vector<float> ref(size_t(rows)*heads*dim);
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                int hi=pos+t;std::vector<double> sc;double mx=-1e100;
                for(int j=0;j<=hi;++j){
                    int off=(j*kv+h/(heads/kv))*dim;double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];
                    sc.push_back(dot*.125);mx=std::max(mx,dot*.125);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                for(int d=0;d<dim;++d){
                    double sum=0;for(int j=0;j<=hi;++j) sum+=sc[j]*v[(j*kv+h/(heads/kv))*dim+d];
                    ref[(t*heads+h)*dim+d]=float(sum/denom);
                }
            }
            const int chunks[3][2]={{0,128},{128,128},{256,61}};
            g::metal::set_optimize(true);
            for(int ci=0;ci<3;++ci){
                const int r0=chunks[ci][0],m=chunks[ci][1];
                const bool is_whole=(r0+m<=pos);
                const int64_t p_arg=is_whole?(int64_t(m)-rows):(pos-r0);
                p::Kvq8 kq{quant?(kc_all.as<int8_t>()+size_t(r0)*n):nullptr,ks_all.as<uint16_t>()+size_t(r0)*(n/32)},
                        vq{quant?(vc_all.as<int8_t>()+size_t(r0)*n):nullptr,vs_all.as<uint16_t>()+size_t(r0)*(n/32)};
                const uint16_t* kp=kc_all.as<uint16_t>()+size_t(r0)*n;
                const uint16_t* vp=vc_all.as<uint16_t>()+size_t(r0)*n;
                float* dst_o=(ci==0)?acc_out.as():part_out.as();
                float* dst_m=(ci==0)?acc_ml.as():piece_ml.as();
                p::attend_batch(nullptr,dq.as(),kp,vp,p_arg,rows,nullptr,0,nullptr,dst_o,dim,heads,kv,.125f,s,
                                0,0,is_whole,kq,vq,nullptr,nullptr,0,nullptr,dst_m);
                if(ci>0) p::merge_attn_piece(acc_out.as(),acc_ml.as(),part_out.as(),piece_ml.as(),rows,heads,dim,s);
            }
            ck(g::stream_synchronize(s));
            g::metal::set_optimize(false);
            char lbl[64];
            std::snprintf(lbl,sizeof lbl,"flash%d_multichunk_%s",dim,quant?"q8":"f16");
            bad+=compare(acc_out.read(ref.size()),ref,lbl,2e-3f);
        }
    }
    // store_q4, store_q4_at, dequant_q4_to_q8, merge_attn_piece parity
    {
        const int n=128,rows=4,ring=6,nb=n/32;
        auto x=values(size_t(rows)*n,1.2f);
        Buffer dx(x),q4(size_t(ring)*nb*18),codes(size_t(ring)*n),scales(size_t(ring)*nb*2),at(8);
        long long pos=4;at.put(&pos,8);
        p::store_q4_at(dx.as(),q4.as<p::block_q4_0>(),n,at.as<long long>(),rows,ring,s);
        ck(g::stream_synchronize(s));
        auto got_q4=q4.read<uint8_t>(size_t(ring)*nb*18);
        for(int r=0;r<rows;++r){
            const int cell=(int(pos)+r)%ring;
            for(int b=0;b<nb;++b){
                float amax=0,mval=0;
                for(int j=0;j<32;++j){float v=x[r*n+b*32+j],av=std::abs(v);if(av>amax||(av==amax&&v>mval)){amax=av;mval=v;}}
                float d=mval/-8.f,id=d!=0.f?1.f/d:0.f;
                const uint8_t* ptr=got_q4.data()+(size_t(cell)*nb+b)*18;
                _Float16 hd;std::memcpy(&hd,ptr,2);
                bad+=float(hd)!=float(_Float16(d));
                for(int j=0;j<16;++j){
                    int q0=std::clamp(int(std::trunc(x[r*n+b*32+j]*id+8.5f)),0,15);
                    int q1=std::clamp(int(std::trunc(x[r*n+b*32+j+16]*id+8.5f)),0,15);
                    bad+=ptr[2+j]!=uint8_t(q0|(q1<<4));
                }
            }
        }
        Buffer q4b(size_t(rows)*nb*18),c2(size_t(rows)*n),s2(size_t(rows)*nb*2);
        p::store_q4(dx.as(),q4b.as<p::block_q4_0>(),n,0,rows,s);
        p::dequant_q4_to_q8(q4b.as<p::block_q4_0>(),c2.as<int8_t>(),s2.as<uint16_t>(),n,rows,s,nullptr);
        ck(g::stream_synchronize(s));
        auto gb=q4b.read<uint8_t>(size_t(rows)*nb*18);
        auto gc=c2.read<int8_t>(size_t(rows)*n);
        auto gs=s2.read<_Float16>(size_t(rows)*nb);
        for(int r=0;r<rows;++r)for(int b=0;b<nb;++b){
            const uint8_t* ptr=gb.data()+(size_t(r)*nb+b)*18;
            _Float16 hd;std::memcpy(&hd,ptr,2);
            bad+=float(gs[r*nb+b])!=float(hd);
            for(int j=0;j<16;++j){
                bad+=gc[r*n+b*32+j]!=int8_t(int(ptr[2+j]&15)-8);
                bad+=gc[r*n+b*32+j+16]!=int8_t(int(ptr[2+j]>>4)-8);
            }
        }
        const int mr=2,mh=3,md=64;
        auto ao=values(mr*mh*md,1.f),po=values(mr*mh*md,.8f),am=values(mr*mh*2,1.5f),pm=values(mr*mh*2,1.2f);
        for(int i=0;i<mr*mh;++i){am[2*i+1]=std::abs(am[2*i+1])+0.5f;pm[2*i+1]=std::abs(pm[2*i+1])+0.5f;}
        std::vector<float> r_ao=ao,r_am=am;
        for(int i=0;i<mr*mh;++i){
            float m0=r_am[2*i],s0=r_am[2*i+1],m1=pm[2*i],s1=pm[2*i+1],mx=std::max(m0,m1);
            float w0=s0*std::exp(m0-mx),w1=s1*std::exp(m1-mx),ss=w0+w1;
            for(int d=0;d<md;++d) r_ao[i*md+d]=(w0*ao[i*md+d]+w1*po[i*md+d])/ss;
            r_am[2*i]=mx;r_am[2*i+1]=ss;
        }
        Buffer bao(ao),bam(am),bpo(po),bpm(pm);
        p::merge_attn_piece(bao.as(),bam.as(),bpo.as(),bpm.as(),mr,mh,md,s);
        ck(g::stream_synchronize(s));
        bad+=compare(bao.read(r_ao.size()),r_ao,"merge_attn_piece out",1e-5f);
        bad+=compare(bam.read(r_am.size()),r_am,"merge_attn_piece ml",1e-5f);
    }
    ck(g::stream_destroy(s));return bad?1:0;
}
