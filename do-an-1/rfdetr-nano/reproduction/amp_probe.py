import statistics,time
import torch
import detect
from detect import *
fp32=read(out/'decision.json')
if fp32['selected'] is None:
    raise SystemExit('No accuracy-positive FP32 method')
method=fp32['selected']
api,core=make_core(checkpoint)
def pair_with_dtype(dtype):
    def call(net,x):
        with torch.autocast('cuda',dtype=dtype):
            y=net(torch.stack((x,x.flip(-1))))
        b=y['pred_boxes'].float();l=y['pred_logits'].float()
        if not (torch.isfinite(b).all() and torch.isfinite(l).all()):
            raise FloatingPointError(dtype)
        return select(b[0],l[0]),select(b[1],l[1],True)
    return call
dev=read(dataset/'valid/_annotations.coco.json')['images'][:32]
folder=dataset/'valid'
tensors=[preprocess(folder,im,api).cuda() for im in dev]
options=[]
for name,dtype in [('fp16',torch.float16),('bf16',torch.bfloat16)]:
    try:
        detect.forward_pair=pair_with_dtype(dtype)
        with torch.inference_mode():
            for i in range(40):detect.forward_pair(core,tensors[i%32])
            torch.cuda.synchronize()
            times=[]
            for i in range(100):
                then=time.perf_counter()
                a,b=detect.forward_pair(core,tensors[i%32]);combine(a,b,method)
                torch.cuda.synchronize()
                times.append((time.perf_counter()-then)*1000)
        val=validate_methods(api,core,f'valid1000_{name}',[method])[method]
        plain=fp32['dev_control']
        entry={'name':name,'dev':val,'observed_pair_ms':statistics.median(times),
               'eligible':val['AP50_95']>=fp32['dev'][method]['AP50_95']-.2 and all(
                  c['AP50_95']>=plain['per_class'][n]['AP50_95'] for n,c in val['per_class'].items())}
        options.append(entry)
        print('AMP_CANDIDATE',name,val['AP50_95'],entry['observed_pair_ms'],entry['eligible'],flush=True)
    except (RuntimeError,FloatingPointError) as e:
        print('AMP_ERROR',name,str(e),flush=True)
eligible=[r for r in options if r['eligible']]
result={'options':options,'selected':None}
if eligible:
    best=min(eligible,key=lambda r:r['observed_pair_ms'])
    result['selected']=best['name']
    detect.forward_pair=pair_with_dtype(torch.float16 if best['name']=='fp16' else torch.bfloat16)
    result['public']=validate_methods(api,core,'public4400_'+best['name'],[method])[method]
ev.save(out/'amp_decision.json',result)
print('AMP_DONE',result['selected'],flush=True)
