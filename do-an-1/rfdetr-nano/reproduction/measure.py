import argparse,importlib.util,json,os,shutil,time
from pathlib import Path
import torch
from pycocotools.cocoeval import COCOeval
out=Path(os.environ['OUT']); audit=Path(os.environ['A']); old=Path(os.environ['V7']); dataset=Path(os.environ['D'])
spec=importlib.util.spec_from_file_location('eval_coco',audit/'eval_coco.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
def read(p):return json.loads(p.read_text())
p=read(old/'eval_4400/protocol.json')
assert p['evaluator_source_sha256']==ev.digest(audit/'eval_coco.py') and p['categories']==ev.CIDS and p['thresholds']['5']==0.0
assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3.5*1024**3
torch.cuda.set_per_process_memory_fraction(.14,0)
def score(gt,path,ids):
    e=COCOeval(gt,gt.loadRes(str(path)),'bbox')
    e.params.imgIds=ids;e.params.catIds=ev.CIDS;e.params.maxDets=[1,10,100]
    e.evaluate();e.accumulate();e.summarize()
    v=e.eval['precision']
    def ap(prec):
        vals=prec[prec>-1]
        return float(vals.mean())*100 if vals.size else None
    def nums(k,area=0):
        return {'AP50_95':ap(v[:,:,k,area,2]),'AP50':ap(v[0,:,k,area,2]),'AP75':ap(v[5,:,k,area,2])}
    return {**nums(slice(None)), 'AP_small':ap(v[:,:,:,1,2]),'n_images':len(ids),
        'per_class':{gt.cats[c]['name']:{**nums(k),'AP_small':nums(k,1)['AP50_95']} for k,c in enumerate(ev.CIDS)}}
def evaluate(tag,kind,checkpoint=None):
    if kind=='valid1000':
        folder=dataset/'valid';gt=ev.COCO(str(folder/'_annotations.coco.json'));ids=sorted(gt.getImgIds());assert len(ids)==1000
    else:
        folder=audit/'coco_val2017/val2017';gt=ev.COCO(str(ev.ANNOTATIONS));ids=p['image_ids'];assert len(ids)==4400
    dest=out/f'{tag}_{kind}';dest.mkdir(exist_ok=True)
    if (dest/'metrics.json').exists():
        return read(dest/'metrics.json')
    if checkpoint:ev.V1=Path(checkpoint)
    forward,mean,std,ckpt,backend,slots=ev.model('pretrained' if tag=='pretrained' else 'baseline','cuda')
    heads=torch.tensor(ev.CIDS if slots==91 else [0,1,2,3,4])
    assert backend==p['backend'] and list(mean)==p['mean'] and list(std)==p['std']
    ev.save(dest/'protocol.json',{'split':kind,'ids':ids,'model':tag,'path':str(ckpt),'sha256':ev.digest(ckpt),'backend':backend,'input':[1,3,384,384], 'categories':ev.CIDS,'class_slots':heads.tolist(),'score_threshold':0.,'maxDets':[1,10,100]})
    writer=ev.JsonArray(dest/'predictions.json')
    start=time.monotonic()
    with torch.inference_mode():
        for n,i in enumerate(gt.loadImgs(ids),1):
            with ev.Image.open(folder/i['file_name']) as opened: im=opened.convert('RGB')
            w,h=im.size
            x=ev.TF.normalize(ev.TF.resize(ev.TF.to_tensor(im),[384,384],antialias=False),mean,std)[None].contiguous()
            boxes,logits=forward(x)
            assert boxes.shape==(1,300,4) and logits.shape==(1,300,slots) and torch.isfinite(boxes).all() and torch.isfinite(logits).all()
            writer.add(ev.predictions(boxes,logits,heads,ev.CIDS,w,h,i['id'],0.))
            if n%1000==0:print('INFERENCE',tag,kind,n,round(time.monotonic()-start,1),flush=True)
    writer.finish();assert writer.total==len(ids)*300
    del forward
    torch.cuda.empty_cache()
    v=score(gt,writer.path,ids);ev.save(dest/'metrics.json',v)
    print('MEASURED',tag,kind,v['AP50_95'],flush=True)
    return v
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--candidate');a=arg.parse_args()
    if a.candidate:
        for kind in ('valid1000','public4400'):evaluate('candidate',kind,a.candidate)
    else:
        evaluate('pretrained','public4400')
        evaluate('pretrained','valid1000')
        evaluate('v7','valid1000',old/'checkpoint_best_total.pth')
        dest=out/'v7_public4400';dest.mkdir(exist_ok=True)
        gt=ev.COCO(str(ev.ANNOTATIONS));v=score(gt,old/'eval_4400/predictions_5.json',p['image_ids'])
        original=read(old/'eval_4400/metrics_5.json')
        assert abs(v['AP50_95']-original['AP50_95'])<1e-9
        ev.save(dest/'metrics.json',v)
        print('BASELINE_DONE',flush=True)
