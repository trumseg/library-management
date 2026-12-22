import json,time
import torch
from PIL import Image
from rfdetr import RFDETRNano
from torchvision.ops import batched_nms,box_iou
from torchvision.transforms import functional as F
from measure import ev,out,old,read,p,dataset,audit,score
from pathlib import Path
import os
old_run=Path(os.environ['OLD'])
checkpoint=old_run/'train/checkpoint_best_total.pth'
device='cuda'
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_float32_matmul_precision('highest')
torch.set_num_threads(2)
assert torch.cuda.mem_get_info()[0]>4*2**30
torch.cuda.set_per_process_memory_fraction(.17,0)
def make_core(path):
    api=RFDETRNano.from_checkpoint(str(path),trust_checkpoint=True,device='cpu')
    assert api.class_names==ev.NAMES
    return api,api.model.model.cuda().float().eval()
def preprocess(folder,row,api):
    with Image.open(folder/row['file_name']) as im:
        rgb=im.convert('RGB')
    return F.normalize(F.resize(F.to_tensor(rgb),[384,384],antialias=False),api.means,api.stds)
def select(boxes,logits,flip=False):
    score,j=logits[:,:5].sigmoid().flatten().topk(300)
    i,classes=j//5,j%5
    x,y,w,h=boxes[i].unbind(-1)
    if flip:x=1-x
    xyxy=torch.stack((x-w/2,y-h/2,x+w/2,y+h/2),dim=-1)
    return xyxy,score,classes
def combine(a,b,method):
    xy,sc,c=a
    xx,ss,cc=b
    if method=='nms':
        boxes=torch.cat((xy,xx)); scores=torch.cat((sc,ss)); cls=torch.cat((c,cc))
        keep=batched_nms(boxes,scores,cls,.65)[:300]
        return boxes[keep],scores[keep],cls[keep]
    ious=box_iou(xy,xx).masked_fill(c[:,None]!=cc[None,:],-1.)
    best,j=ious.max(1)
    match=best>=.55
    boxes=(xy*sc[:,None]+xx[j]*ss[j,None])/(sc+ss[j]).clamp_min(1e-12)[:,None]
    boxes=torch.where(match[:,None],boxes,xy)
    if method=='refine':
        return boxes,sc,c
    scores=torch.where(match,(sc+ss[j])/2,sc*.90)
    extra=ious.max(0).values<.55
    boxes=torch.cat((boxes,xx[extra])); scores=torch.cat((scores,ss[extra]*.90)); cls=torch.cat((c,cc[extra]))
    keep=batched_nms(boxes,scores,cls,.72)[:300]
    return boxes[keep],scores[keep],cls[keep]
def coco_rows(answers,im):
    xyxy,scores,classes=answers
    xy0=xyxy[:,:2];wh=(xyxy[:,2:]-xy0).clamp_min(0)
    scale=xyxy.new_tensor([im['width'],im['height'],im['width'],im['height']])
    coords=(torch.cat((xy0,wh),dim=1)*scale).tolist()
    return [dict(image_id=im['id'],category_id=ev.CIDS[k],score=s,bbox=b) for s,k,b in zip(scores.tolist(),classes.tolist(),coords) if s>0.]
def forward_pair(core,x):
    pair=torch.stack((x,x.flip(-1)))
    y=core(pair)
    return select(y['pred_boxes'][0],y['pred_logits'][0]),select(y['pred_boxes'][1],y['pred_logits'][1],True)
def validate_methods(api,core,scope,methods):
    folder=dataset/'valid' if scope.startswith('valid1000') else audit/'coco_val2017/val2017'
    gt=ev.COCO(str(folder/'_annotations.coco.json') if scope.startswith('valid1000') else str(ev.ANNOTATIONS))
    ids=sorted(gt.getImgIds()) if scope.startswith('valid1000') else p['image_ids']
    assert len(ids)==(1000 if scope.startswith('valid1000') else 4400)
    writers={k:ev.JsonArray(out/f'{scope}_{k}_predictions.json') for k in methods}
    with torch.inference_mode():
        for index,im in enumerate(gt.loadImgs(ids),1):
            x=preprocess(folder,im,api).cuda()
            a,b=forward_pair(core,x)
            for k,w in writers.items():w.add(coco_rows(combine(a,b,k),im))
            if index%1000==0:print('INFERENCE',scope,index,flush=True)
    results={}
    for k,w in writers.items():
        w.finish();result=score(gt,w.path,ids);results[k]=result
        ev.save(out/f'{scope}_{k}_metrics.json',result)
        print('METRIC',scope,k,result['AP50_95'],flush=True)
    return results
if __name__=='__main__':
    api,core=make_core(checkpoint)
    valid=validate_methods(api,core,'valid1000',['refine','nms','fusion'])
    reference=read(old_run/'candidate_valid1000/metrics.json')
    compliant=[k for k,m in valid.items() if m['AP50_95']>reference['AP50_95'] and all(v['AP50_95']>=reference['per_class'][c]['AP50_95'] for c,v in m['per_class'].items())]
    eligible=compliant or [k for k,m in valid.items() if m['AP50_95']>reference['AP50_95']]
    if not eligible:
        ev.save(out/'decision.json',{'selected':None,'dev':valid,'dev_control':reference})
    else:
        chosen=max(eligible,key=lambda k:valid[k]['AP50_95'])
        print('SELECTED',chosen,chosen in compliant,flush=True)
        last=validate_methods(api,core,'public4400',[chosen])[chosen]
        prior=read(old_run/'v7_public4400/metrics.json')
        plain=read(old_run/'candidate_public4400/metrics.json')
        ev.save(out/'decision.json',{'selected':chosen,'all_class_dev_gate':chosen in compliant,'dev':valid,
            'dev_control':reference,'public':last,'v9_plain':plain,'v7':prior,'checkpoint':str(checkpoint),'sha256':ev.digest(checkpoint),
            'public_class_delta_v7':{k:v['AP50_95']-prior['per_class'][k]['AP50_95'] for k,v in last['per_class'].items()}})
    print('DETECT_DONE',flush=True)
