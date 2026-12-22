import statistics,subprocess,time
from detect import *
from measure import p
def state():
    return {'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,utilization.gpu,memory.used','--format=csv,noheader'],text=True).strip(),
            'processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True).splitlines()}
start=state()
folder=Path('/home/edabk/hieu/data/coco5_v1/valid')
ids=p['excluded_validation_ids'][:32]
lookup={x['id']:x for x in read(folder/'_annotations.coco.json')['images']}
images=[lookup[i] for i in ids]
cfg=read(out/'decision.json')
precision=read(out/'amp_decision.json')['selected']
assert precision in ('fp16','bf16')
dtype=torch.float16 if precision=='fp16' else torch.bfloat16
def amp(net,x):
    with torch.autocast('cuda',dtype=dtype):
        return net(x)
def fast_pair(net,x):
    y=amp(net,torch.stack((x,x.flip(-1))))
    b=y['pred_boxes'].float();s=y['pred_logits'].float()
    return select(b[0],s[0]),select(b[1],s[1],True)

def quantile(vals):
    t=torch.tensor(vals)
    return {n:float(t.quantile(q)) for n,q in [('p50',.5),('p95',.95)]}
def run(tag):
    pure=tag=='pretrained'; tuned=tag=='optimized'
    if pure:
        api=RFDETRNano(pretrain_weights='/home/edabk/hieu/.cache/rfdetr/rf-detr-nano.pth',device='cpu')
        core=api.model.model.cuda().float().eval()
    else:
        api,core=make_core(checkpoint)
    prepared=[preprocess(folder,im,api).cuda() for im in images]
    ready=[torch.stack((x,x.flip(-1))) if tuned else x[None] for x in prepared]
    cocoids=torch.tensor(ev.CIDS,device='cuda')
    def pipeline(i):
        im=images[i%32]
        x=preprocess(folder,im,api).cuda()
        if tuned:
            a,b=fast_pair(core,x)
            return coco_rows(combine(a,b,cfg['selected']),im)
        y=core(x[None]);logits=y['pred_logits'][0]
        if pure:logits=logits.index_select(1,cocoids)
        return coco_rows(select(y['pred_boxes'][0],logits),im)
    rows=[]
    with torch.inference_mode():
        for repeat in range(3):
            for i in range(50):amp(core,ready[i%32])
            torch.cuda.synchronize()
            events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(300)]
            for i,(a,b) in enumerate(events):
                a.record();amp(core,ready[i%32]);b.record()
            torch.cuda.synchronize()
            fwd=[a.elapsed_time(b) for a,b in events]
            for i in range(50):pipeline(i)
            torch.cuda.synchronize()
            elapsed=[]
            for i in range(300):
                begin=time.perf_counter();pipeline(i);elapsed.append((time.perf_counter()-begin)*1000)
            row={'forward':quantile(fwd),'pipeline':quantile(elapsed),'fps':300000/sum(elapsed),'forward_samples_ms':fwd,'pipeline_samples_ms':elapsed}
            rows.append(row);print('SPEED',tag,repeat+1,row['forward'],row['pipeline'],row['fps'],flush=True)
    return {'runs':rows,'summary':{**{k:{q:statistics.median(r[k][q] for r in rows) for q in ('p50','p95')} for k in ('forward','pipeline')},'fps':statistics.median(r['fps'] for r in rows)}}
result={'start_state':start,'image_ids':ids,'repeat':3,'warmup':50,'iterations':300,'precision':precision,'TF32':False,'torch':str(torch.__version__),'cuda':torch.version.cuda,'stages':{}}
for tag in ['optimized']:
    result['stages'][tag]=run(tag)
    ev.save(out/'speed_amp.json',result)
print('BENCH_DONE',flush=True)
