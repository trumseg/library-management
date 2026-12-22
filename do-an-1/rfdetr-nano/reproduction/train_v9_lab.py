from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,hashlib,math,time,traceback,shutil,importlib.metadata as md,gc
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from rfdetr import RFDETRNano
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRDataModule
import rfdetr.training as training
import rfdetr.training.module_model as mm
from rfdetr.training.callbacks.best_model import BestModelCallback,RFDETREarlyStopping
from rfdetr.utilities.io import _safe_torch_load
ROOT=Path('/home/edabk/hieu');RUN=Path(os.environ['TRAIN_RUN']);V1=Path(os.environ['V1_REPORT']);DATA=Path(os.environ["DATA16"]);WEIGHTS=ROOT/'.cache/rfdetr/rf-detr-nano.pth';SEED=20261016
assert Path(sys.prefix)==ROOT/'code/.venv-rfdetr-nano' and md.version('rfdetr')=='1.11.2'
def scalar(v):
 if isinstance(v,torch.Tensor):return v.detach().cpu().item() if v.numel()==1 else v.detach().cpu().tolist()
 if hasattr(v,'item'):return v.item()
 return str(v)
def save(n,d):
 dest=RUN/n;temp=dest.with_suffix(dest.suffix+'.tmp');temp.write_text(json.dumps(d,indent=2,ensure_ascii=False,default=scalar));temp.replace(dest)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
classes=['person','car','motorcycle','tv','cell phone'];mapping=json.loads((V1/'class_mapping.json').read_text());assert classes==[r['name'] for r in mapping]==RFDETRNano._load_classes(str(DATA));assert RFDETRNano._detect_num_classes_for_training(str(DATA))==5
assert json.loads((V1/'dataset_validation.json').read_text())['status']=='passed'
save('environment_before.json',{d.metadata['Name']:d.version for d in md.distributions()})
V1_RUN=Path(os.environ["V1_RUN"])
V2_RUN=Path(os.environ["V"])
PAIR=Path(os.environ["PAIR"])
SIZE=int(os.environ["POOL_SIZE"])
DATASET_REPORT=PAIR/"dataset_manifest.json"
dataset_record=json.loads(DATASET_REPORT.read_text())
dataset_hashes={}
for part,count in (("train",SIZE),("valid",1000),("test",1000)):
 annotation=DATA/part/"_annotations.coco.json"
 assert (sum(1 for _ in (DATA/part).glob("*.jpg")),len(json.loads(annotation.read_text())["images"]))==(count,count)
 dataset_hashes[part]=sha(annotation)
np_valid_ids={im["id"] for im in json.loads((DATA/"valid/_annotations.coco.json").read_text())["images"]}
assert np_valid_ids==set(dataset_record["dev"])
assert np_valid_ids.isdisjoint(dataset_record[f"train{SIZE}"])
save("dataset_audit.json",{"statistics":str(DATASET_REPORT),"dataset":str(DATA),"annotation_sha256":dataset_hashes,
                         "train_images":SIZE,"valid_images":1000,"test_images":1000})
protected_files=[
 WEIGHTS, V1_RUN/"checkpoint_best_total.pth", V1_RUN/"train_main.py",
 V1_RUN/"requested_config.json", V1_RUN/"resolved_train_config.json", V1_RUN/"resolved_model_config.json",
 V1_RUN/"class_mapping.json", V1/"baseline/installed_coco_mapping.json",
 DATA/"train/_annotations.coco.json", DATA/"valid/_annotations.coco.json", DATA/"test/_annotations.coco.json", DATASET_REPORT,
 V2_RUN/"checkpoint_best_total.pth", V2_RUN/"train_main.py", V2_RUN/"initialization_audit.json",
 V2_RUN/"requested_config.json", V2_RUN/"resolved_model_config.json", V2_RUN/"resolved_train_config.json",
]
protected={str(path):sha(path) for path in protected_files}
save("protected_before.json", protected)
assert protected[str(WEIGHTS)]=="d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d"
assert protected[str(V1_RUN/"checkpoint_best_total.pth")]==json.loads((V1_RUN/"selected_checkpoint.json").read_text())["sha256"]
assert protected[str(V2_RUN/"checkpoint_best_total.pth")]==json.loads((V2_RUN/"selected_checkpoint.json").read_text())["sha256"]
kwargs=json.loads((V2_RUN/"requested_config.json").read_text())
kwargs["dataset_dir"]=str(DATA)
EXPECTED_MICROBATCHES, train_remainder=divmod(16000,kwargs["batch_size"])
EXPECTED_UPDATES, accumulation_remainder=divmod(EXPECTED_MICROBATCHES,kwargs["grad_accum_steps"])
assert train_remainder==accumulation_remainder==0 and (EXPECTED_MICROBATCHES,EXPECTED_UPDATES)==(8000,2000)
kwargs["output_dir"]=str(RUN)
kwargs["seed"]=SEED
kwargs["warmup_epochs"]=0.5
kwargs["lr"]=2e-5
save('requested_config.json',kwargs);save('class_mapping.json',mapping)
summary={'status':'preflight','started_utc':datetime.now(timezone.utc).isoformat(),'run':str(RUN),'pretrained_path':str(WEIGHTS),'pretrained_sha256':sha(WEIGHTS),'initialization':'original pretrained with five foreground COCO rows mapped, extra slot unchanged','test_calls':0,'test_data_calls':0,'epochs_completed':0,'gradient_checks':0,'first_parameter_update':None,'gpu_allocator_limit_fraction':0.14,'minimum_disk_free_bytes':3*1024**3,'baseline_reference':str(V1/'baseline'),'baseline_pretrained_mAP50':0.7460884787959746,'baseline_pretrained_mAP50_95':0.4845244420742633};history=[];holder={}
pl.seed_everything(SEED,workers=True);torch.set_num_threads(2)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.cuda.mem_get_info()[0]>int(3.5*1024**3),'Shared GPU does not have preflight headroom'
assert shutil.disk_usage(RUN).free>5*1024**3
torch.cuda.set_per_process_memory_fraction(0.14,0)
reference=_safe_torch_load(str(WEIGHTS),trust=True)['model'];original_load=mm.load_pretrain_weights

TRAINABLE_NAMES = {f"bbox_embed.layers.{layer}.{kind}" for layer in range(3) for kind in ("weight", "bias")}
BBOX_NAMES = frozenset(TRAINABLE_NAMES)
VIT_TAIL = "backbone.0.encoder.encoder.encoder.layer.11."
initial_parameter_hashes = {}
get_original_groups = mm.get_param_dict
def groups_with_vit_lr(args, model):
    vit_ids = {id(p) for name,p in model.named_parameters() if name.startswith(VIT_TAIL)}
    groups=[]
    for group in get_original_groups(args,model):
        for is_vit in (False,True):
            members=[p for p in group["params"] if (id(p) in vit_ids)==is_vit]
            if members:
                groups.append({**group,"params":members,"lr":2e-6 if is_vit else group["lr"]})
    assert all("lr" in g for g in groups)
    return groups
mm.get_param_dict=groups_with_vit_lr

def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def audit_weight_load(net, config, *args, **kw):
    result = original_load(net, config, *args, **kw)
    assert config.num_classes == 5 and net.class_embed.out_features == 6
    coco_names = json.loads((V1/"baseline/installed_coco_mapping.json").read_text())
    rows_by_label = sorted(mapping, key=lambda row: row["training_label"])
    assert [row["training_label"] for row in rows_by_label] == list(range(5))
    ids = [row["coco_category_id"] for row in rows_by_label]
    assert ids == [1,3,4,72,77] and [coco_names[str(i)] for i in ids] == classes
    # Preserve the extra slot exactly as the v1 loader initialized it.
    keys = {f"class_embed.{suffix}" for suffix in ("weight","bias")}
    keys.update(f"transformer.enc_out_class_embed.{group}.{suffix}"
                for group in range(config.group_detr) for suffix in ("weight","bias"))
    state = net.state_dict()
    assert keys <= state.keys()
    assert {key for key in state if "class_embed." in key} == keys
    rows = []
    with torch.no_grad():
        for name,value in state.items():
            source = reference.get(name)
            if name in keys:
                assert source.shape[0] == 91 and value.shape[0] == 6
                assert torch.equal(value.cpu(), source[:6].cpu()), name
                before = value.cpu().clone()
                value[:5].copy_(source[ids])
                assert torch.equal(value[:5].cpu(), source[ids].cpu()), name
                assert torch.equal(value[5].cpu(), before[5]), name
                status = "foreground_rows_reindexed_extra_slot_unchanged"
            elif name == "_kp_active_mask" and source is None and value.numel() == 0:
                status = "library_generated_empty_buffer"
            else:
                assert source is not None and torch.equal(value.cpu(), source.cpu()), name
                status = "unchanged_from_pretrained"
            rows.append({"key":name, "status":status, "shape":list(value.shape)})
    save("initialization_audit.json",{
        "foreground_coco_ids":ids,"mapping":rows_by_label,"extra_slot":{"target":5,"source_row":5,"same_as_v1":True},
        "remapped_head_tensors":sorted(keys), "head_count":len(keys)//2,
        "source_checkpoint":str(WEIGHTS),"source_sha256":summary["pretrained_sha256"],
        "tensors":rows,
    })
    assert json.loads((RUN/"initialization_audit.json").read_text())==json.loads((V2_RUN/"initialization_audit.json").read_text())
    v7=Path(os.environ["V7"])/"checkpoint_best_total.pth"
    init=_safe_torch_load(str(v7),trust=True)["model"]
    net.load_state_dict(init,strict=True)
    save("actual_initialization.json",{"path":str(v7),"sha256":sha(v7)})
    initial_parameter_hashes.clear()
    total_params = 0
    trainable_params = 0
    matched_names = set()
    vit_names={name for name,_ in net.named_parameters() if name.startswith(VIT_TAIL)}
    assert len(vit_names)==18
    TRAINABLE_NAMES.update(vit_names)
    for name, param in net.named_parameters():
        enabled = name in TRAINABLE_NAMES
        param.requires_grad_(enabled)
        initial_parameter_hashes[name] = tensor_hash(param)
        total_params += param.numel()
        if enabled:
            matched_names.add(name)
            trainable_params += param.numel()
    assert matched_names == TRAINABLE_NAMES and total_params == 30161468 and trainable_params == 1907844
    save("trainable_scope.json", {
        "comparison_run": os.environ["V5"],
        "trainable_names": sorted(matched_names),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": total_params - trainable_params,
        "only_experimental_change_from_v5": "V7 initialization. Update bbox regression head and last ViT block at low LR.",
        "initial_parameter_sha256": initial_parameter_hashes,
    })
    return result
mm.load_pretrain_weights=audit_weight_load
def disk_guard():
 if shutil.disk_usage(RUN).free<summary['minimum_disk_free_bytes']:raise RuntimeError('Disk free below3GiB reserve; stop safely')
VALIDATION_STEPS=(250,500,1000,1500,2000)
step_history=[]
seen_train_ids=[]

class Audit(pl.Callback):
 def on_fit_start(self,trainer,module):
  assert module.model_config.num_classes==5 and module.model.class_embed.out_features==6 and module.automatic_optimization
  assert trainer.max_epochs==50 and trainer.accumulate_grad_batches==4 and trainer.num_sanity_val_steps==0
  assert trainer.precision=='bf16-mixed'
  trainable = {name: parameter for name, parameter in module.model.named_parameters() if parameter.requires_grad}
  assert set(trainable) == TRAINABLE_NAMES
  optimizer_parameters = [param for group in trainer.optimizers[0].param_groups for param in group["params"]]
  assert len(optimizer_parameters) == len(TRAINABLE_NAMES) and {id(param) for param in optimizer_parameters} == {id(param) for param in trainable.values()}
  self.head=module.model.bbox_embed.layers[-1].weight;self.initial_head=self.head.detach().cpu().clone()
  self.group_info=[{'group':i,'initial_lr':g['lr'],'weight_decay':g.get('weight_decay'),'parameters':sum(p.numel() for p in g['params'])} for i,g in enumerate(trainer.optimizers[0].param_groups)]
  summary.update(status='training',precision=trainer.precision,train_batches=trainer.num_training_batches,validation_batches=trainer.num_val_batches,head_slots=6,num_foreground_classes=5,optimizer_groups=self.group_info,first_global_step=int(trainer.global_step))
  assert trainer.global_step==0 and not list(RUN.glob('*.pth'))
  assert trainer.max_steps==-1 and trainer.val_check_interval==1000 and trainer.estimated_stepping_batches==100000
  summary["validation_steps_requested"]=list(VALIDATION_STEPS)
  summary["estimated_steps_for_preserved_lr_schedule"]=int(trainer.estimated_stepping_batches)
  summary["optimizer_updates_per_epoch"]=EXPECTED_UPDATES
  save('status.json',summary)
 def on_train_epoch_start(self,trainer,module):
  disk_guard();self.started=time.perf_counter();self.loss_sum=0.;self.micro_count=0;self.epoch_gradient_checks=0;torch.cuda.reset_peak_memory_stats()
 def on_before_backward(self,trainer,module,loss):
  value=float(loss.detach().float().cpu())
  if not math.isfinite(value):raise RuntimeError('Nonfinite loss; stop before backward')
  self.loss_sum+=value*4;self.micro_count+=1
 def on_before_optimizer_step(self,trainer,module,optimizer):
  grads=[p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
  if not grads or not bool(torch.stack([torch.isfinite(g).all() for g in grads]).all().item()):raise RuntimeError('Nonfinite gradient; stop before optimizer update')
  self.epoch_gradient_checks+=1;summary['gradient_checks']+=1
 def on_train_batch_end(self,trainer,module,outputs,batch,batch_idx):
  seen_train_ids.extend(int(t["image_id"].item()) for t in batch[1])
  if summary['first_parameter_update'] is None and trainer.global_step>0:
   delta=float((self.head.detach().cpu()-self.initial_head).abs().max())
   if delta>0:summary['first_parameter_update']={'parameter':'model.bbox_embed.layers.2.weight','epoch':trainer.current_epoch+1,'batch':batch_idx+1,'global_step':int(trainer.global_step),'max_abs_change':delta}
  if (batch_idx+1)%50==0 or batch_idx==0:
   disk_guard();free,total=torch.cuda.mem_get_info();save('live_progress.json',{'epoch':trainer.current_epoch+1,'batch':batch_idx+1,'total_batches':trainer.num_training_batches,'global_step':int(trainer.global_step),'elapsed_epoch_seconds':time.perf_counter()-self.started,'raw_train_loss_mean':self.loss_sum/max(1,self.micro_count),'gpu_allocated_MiB':torch.cuda.memory_allocated()/2**20,'gpu_reserved_MiB':torch.cuda.memory_reserved()/2**20,'gpu_free_MiB':free/2**20,'gradient_checks':summary['gradient_checks'],'first_parameter_update':summary['first_parameter_update']})
   print('TRAIN_PROGRESS',trainer.current_epoch+1,batch_idx+1,trainer.num_training_batches,'step',trainer.global_step,flush=True)
 def on_validation_start(self,trainer,module):
  if trainer.sanity_checking:raise RuntimeError('Unexpected pre-update sanity validation')
  assert trainer.global_step>0 and summary['first_parameter_update'] is not None,'No updated model available for checkpoint selection'
  disk_guard()
 def on_validation_end(self,trainer,module):
  metrics={k:float(v.detach().cpu()) for k,v in trainer.callback_metrics.items() if isinstance(v,torch.Tensor) and v.numel()==1 and k.startswith('val/')}
  for key in ['val/loss','val/mAP_50','val/mAP_50_95']:
   assert key in metrics and math.isfinite(metrics[key]),'Missing/nonfinite validation metric '+key
  assert 0<=metrics['val/mAP_50_95']<=1 and 0<=metrics['val/mAP_50']<=1
  self.validation=metrics;disk_guard()
  step=int(trainer.global_step)
  assert len(step_history)<len(VALIDATION_STEPS) and step==VALIDATION_STEPS[len(step_history)]
  dataset=trainer.datamodule._dataset_val
  assert len(dataset)==1000
  assert np_valid_ids==set(dataset.ids)
  rates=[float(group["lr"]) for group in trainer.optimizers[0].param_groups]
  assert math.isclose(max(rates),2e-5*min(step/1000,1),rel_tol=.005),rates
  step_history.append({"epoch":int(trainer.current_epoch)+1,"global_step":step,
                       "images":1000,"lr_max":max(rates),"lr_min":min(rates),
                       "microbatches_processed":self.micro_count,"validation":metrics})
  assert self.micro_count==4*step
  save("step_validation.json",step_history)
  save("training_exposure.json",{"optimizer_step":step,"seen":len(seen_train_ids),"unique_images":len(set(seen_train_ids)),"image_ids_in_order":seen_train_ids})
  print("STEP_VALIDATION",json.dumps(step_history[-1],default=scalar),flush=True)
  if step==VALIDATION_STEPS[-1]:
   torch.save({k:v.detach().cpu() for k,v in module.model.state_dict().items()},RUN/"final_weights.tmp")
   trainer.should_stop=True
 def on_train_epoch_end(self,trainer,module):
  disk_guard();best=next(cb for cb in trainer.callbacks if isinstance(cb,BestModelCallback));early=next(cb for cb in trainer.callbacks if isinstance(cb,RFDETREarlyStopping))
  row={'epoch':trainer.current_epoch+1,'global_step':int(trainer.global_step),'train_loss_raw_mean':self.loss_sum/max(1,self.micro_count),'microbatches':self.micro_count,'gradient_checks':self.epoch_gradient_checks,'all_gradients_finite':True,'validation':self.validation,'learning_rates':[g['lr'] for g in trainer.optimizers[0].param_groups],'lr_min':min(g['lr'] for g in trainer.optimizers[0].param_groups),'lr_max':max(g['lr'] for g in trainer.optimizers[0].param_groups),'wall_seconds_to_epoch_end_hook':time.perf_counter()-self.started,'peak_gpu_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_gpu_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'gpu_free_MiB':torch.cuda.mem_get_info()[0]/2**20,'disk_free_bytes':shutil.disk_usage(RUN).free,'best_checkpoint':best.best_model_path,'best_score':scalar(best.best_model_score),'early_stopping_best_score':scalar(early.best_score),'early_stopping_wait_count':early.wait_count,'should_stop':bool(trainer.should_stop),'checkpoint_files':[{'name':f.name,'bytes':f.stat().st_size} for f in RUN.iterdir() if f.suffix in ['.pth','.ckpt']]}
  assert self.micro_count==EXPECTED_MICROBATCHES and self.epoch_gradient_checks==EXPECTED_UPDATES
  history.append(row);summary.update(epochs_completed=len(history),global_step=int(trainer.global_step),latest_epoch=row)
  save('epoch_history.json',history);save('status.json',summary)
  import csv
  with (RUN/'epoch_summary.csv').open('w',newline='') as f:
   fields=['epoch','global_step','train_loss','val_loss','mAP50','mAP50_95','lr_min','lr_max','seconds','peak_gpu_MiB','early_stop_wait'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
   for r in history:writer.writerow(dict(zip(fields,[r['epoch'],r['global_step'],r['train_loss_raw_mean'],r['validation']['val/loss'],r['validation']['val/mAP_50'],r['validation']['val/mAP_50_95'],r['lr_min'],r['lr_max'],r['wall_seconds_to_epoch_end_hook'],r['peak_gpu_allocated_MiB'],r['early_stopping_wait_count']])))
  assert not list(RUN.glob('checkpoint_*.ckpt')) and len(row['checkpoint_files'])<=3
  if len(history)==5:
   save('progress_after_5_epochs.json',{'epochs':history,'baseline_reference':summary['baseline_reference'],'note':'native training evaluator collection differs from canonical target5 baseline; final CPU FP32 evaluation required','training_continues':not trainer.should_stop})
   text='\n'.join([f"Epoch {r['epoch']}: train loss={r['train_loss_raw_mean']:.5f}, val loss={r['validation']['val/loss']:.5f}, native mAP50-95={r['validation']['val/mAP_50_95']:.6f}, time={r['wall_seconds_to_epoch_end_hook']:.1f}s" for r in history])
   (RUN/'progress_after_5_epochs.md').write_text('# Tiến độ sau5 epoch\n\n'+text+'\n\nTiếp tục cấu hình đã chốt nếu không có lỗi/early stopping. Chưa so trực tiếp với baseline trước đánh giá CPU FP32 cuối.\n')
  print('EPOCH_AUDIT',json.dumps(row,default=scalar),flush=True)
original_setup=RFDETRDataModule.setup
def guarded_setup(self,stage):
 if stage=='test':summary['test_data_calls']+=1;raise RuntimeError('Test stage forbidden')
 return original_setup(self,stage)
def no_test_data(*args,**kw):summary['test_data_calls']+=1;raise RuntimeError('Test dataloader forbidden')
RFDETRDataModule.setup=guarded_setup;RFDETRDataModule.test_dataloader=no_test_data
original_train_loader=RFDETRDataModule.train_dataloader
class PairedSampler(torch.utils.data.Sampler):
 def __init__(self,n):self.n=n
 def __len__(self):return 16000
 def __iter__(self):
  rng=torch.Generator().manual_seed(SEED)
  for _ in range(16000//self.n):yield from torch.randperm(self.n,generator=rng).tolist()
def pair_train_loader(self):
 loader=original_train_loader(self)
 assert len(loader.dataset)==SIZE
 return torch.utils.data.DataLoader(loader.dataset,batch_size=loader.batch_size,sampler=PairedSampler(SIZE),
  num_workers=loader.num_workers,collate_fn=loader.collate_fn,pin_memory=loader.pin_memory,drop_last=True,
  persistent_workers=loader.persistent_workers,worker_init_fn=loader.worker_init_fn,prefetch_factor=loader.prefetch_factor)
RFDETRDataModule.train_dataloader=pair_train_loader
original_factory=training.build_trainer
def audited_factory(tc,mc,**kw):
 assert tc.epochs==50 and not tc.resume and tc.run_test is False and mc.num_classes==5 and tc.grad_accum_steps==4 and not tc.use_ema
 assert tc.lr==2e-5 and tc.lr_encoder==1e-5 and tc.early_stopping and tc.eval_interval==1 and tc.checkpoint_interval==51
 save('resolved_train_config.json',json.loads(tc.model_dump_json()));save('resolved_model_config.json',json.loads(mc.model_dump_json()))
 reference_train=json.loads((V2_RUN/"resolved_train_config.json").read_text())
 current_train=json.loads(tc.model_dump_json())
 reference_model=json.loads((V2_RUN/"resolved_model_config.json").read_text())
 current_model=json.loads(mc.model_dump_json())
 changed_train={key:[reference_train.get(key),current_train.get(key)] for key in reference_train.keys()|current_train.keys() if reference_train.get(key)!=current_train.get(key)}
 changed_model={key:[reference_model.get(key),current_model.get(key)] for key in reference_model.keys()|current_model.keys() if reference_model.get(key)!=current_model.get(key)}
 save("config_parity.json",{"reference_run":str(V2_RUN),"train_diffs":changed_train,"model_diffs":changed_model,
                            "microbatches_per_epoch":EXPECTED_MICROBATCHES,"optimizer_updates_per_epoch":EXPECTED_UPDATES})
 assert set(changed_train)=={"dataset_dir","output_dir","seed","warmup_epochs","lr"} and not changed_model,(changed_train,changed_model)
 trainer=original_factory(tc,mc,**kw,enable_model_summary=False,log_every_n_steps=25,deterministic='warn',val_check_interval=1000,limit_train_batches=8000)
 trainer.callbacks.insert(0,Audit())
 loop=trainer.fit_loop.epoch_loop
 original_val_check=loop._should_check_val_fx
 def milestone_val_check(data_fetcher):
  step=int(trainer.global_step)
  return (step in VALIDATION_STEPS and step not in {row["global_step"] for row in step_history}
          and original_val_check(data_fetcher))
 loop._should_check_val_fx=milestone_val_check
 save("runtime_validation_config.json",{"optimizer_steps":list(VALIDATION_STEPS),"validation_check_microbatch_interval":1000,
                                        "stop_after":2000,"warmup_optimizer_steps":1000,
                                        "scheduler_estimated_optimizer_steps":100000,"selection_metric":"val/mAP_50_95"})
 def blocked_test(*args,**kwargs):summary['test_calls']+=1;raise RuntimeError('trainer.test forbidden')
 trainer.test=blocked_test;holder['trainer']=trainer
 cbs=[]
 for cb in trainer.callbacks:
  record={'class':type(cb).__name__}
  for a in ['monitor','mode','save_top_k','_every_n_epochs','min_delta','patience','_run_test','_monitor_regular','_monitor_ema']:
   if hasattr(cb,a):record[a]=getattr(cb,a)
  if hasattr(cb,'_run_test'):assert cb._run_test is False
  if isinstance(cb,BestModelCallback):assert cb.monitor=='val/mAP_50_95' and cb.mode=='max' and cb.save_top_k==1 and cb.best_model_score is None
  if isinstance(cb,RFDETREarlyStopping):assert cb.patience==10 and abs(cb.min_delta-.001)<1e-12
  if isinstance(cb,ModelCheckpoint) and not isinstance(cb,BestModelCallback) and cb.save_top_k==-1:assert cb._every_n_epochs==51
  cbs.append(record)
 save('actual_callbacks.json',cbs)
 return trainer
training.build_trainer=audited_factory
try:
 print('START_MAIN_TRAIN',str(RUN),'pretrained',str(WEIGHTS),flush=True)
 model=RFDETRNano(device='cuda',pretrain_weights=str(WEIGHTS));assert model.model_config.resolution==384
 save('pretrained_initial_model.json',{'class_names':model.class_names,'head_slots':model.model.model.class_embed.out_features,'weights_sha256':summary['pretrained_sha256']})
 model.train(**kwargs)
 trainer=holder['trainer']
 assert len(history)==summary['epochs_completed']==1 and trainer.global_step==2000
 assert [row["global_step"] for row in step_history]==list(VALIDATION_STEPS)
 picked=max(step_history,key=lambda row:row["validation"]["val/mAP_50_95"])
 assert summary['first_parameter_update'] and summary['test_calls']==summary['test_data_calls']==0
 best=next(cb for cb in trainer.callbacks if isinstance(cb,BestModelCallback));selected=RUN/'checkpoint_best_total.pth';assert selected.exists() and Path(best.best_model_path).exists()
 payload=_safe_torch_load(str(selected),trust=True)
 assert payload.get("global_step",0)==picked["global_step"]
 saved_model = payload["model"]
 changed = sorted(name for name, digest in initial_parameter_hashes.items()
                  if tensor_hash(saved_model[name]) != digest)
 assert set(changed) <= TRAINABLE_NAMES and set(changed)&BBOX_NAMES and set(changed)-BBOX_NAMES, changed
 save("frozen_checkpoint_audit.json", {
     "verified_against_v7_initialization": True,
     "checkpoint": str(selected),
     "global_step": picked["global_step"],
     "changed_parameter_keys": changed,
     "unchanged_parameter_tensors": len(initial_parameter_hashes) - len(changed),
 })
 assert picked["validation"]["val/mAP_50_95"]==scalar(best.best_model_score)
 assert not list(RUN.glob('checkpoint_*.ckpt')) and (RUN/'last.ckpt').exists() and len([*RUN.glob('*.pth'),*RUN.glob('*.ckpt')])<=3
 save('selected_checkpoint.json',{'path':str(selected),'sha256':sha(selected),'checkpoint_epoch_zero_based':payload.get('epoch'),'checkpoint_global_step':payload.get('global_step'),'best_regular_path':best.best_model_path,'native_validation_mAP50_95':scalar(best.best_model_score),'selection':'highest mAP50-95 on 1000 independent dev images among steps 250, 500, 1000, 1500 and 2000','pretrained_unchanged':sha(WEIGHTS)==summary['pretrained_sha256']})
 assert sha(WEIGHTS)==summary['pretrained_sha256']
 early=next(cb for cb in trainer.callbacks if isinstance(cb,RFDETREarlyStopping))
 summary.update(status='training_finished_eval_4400_pending',stop_reason='planned_optimizer_step_2000',early_stop_wait_count=early.wait_count,best_checkpoint=str(selected),finished_training_utc=datetime.now(timezone.utc).isoformat())
 assert trainer.should_stop and trainer.global_step==2000
 assert len(seen_train_ids)==16000 and len(set(seen_train_ids))==SIZE
 assert set(seen_train_ids)==set(dataset_record[f"train{SIZE}"])
 final_weights=_safe_torch_load(str(RUN/"final_weights.tmp"),trust=True)
 assert set(final_weights)==set(payload["model"])
 final_changed={k for k,h in initial_parameter_hashes.items() if tensor_hash(final_weights[k])!=h}
 assert final_changed<=TRAINABLE_NAMES and final_changed&BBOX_NAMES and final_changed-BBOX_NAMES
 torch.save({**payload,"model":final_weights,"global_step":2000},RUN/"checkpoint_step2000.pth")
 (RUN/"final_weights.tmp").unlink()
 save("final_checkpoint.json",{"path":str(RUN/"checkpoint_step2000.pth"),"sha256":sha(RUN/"checkpoint_step2000.pth"),"global_step":2000})
 print('TRAINING_FINISHED',json.dumps(summary,default=scalar),flush=True)
except BaseException as exc:
 summary.update(status='stopped_safely_with_error',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),stopped_utc=datetime.now(timezone.utc).isoformat());print('TRAINING_STOPPED',json.dumps(summary,default=scalar),flush=True);raise
finally:
 save('status.json',summary);save('epoch_history.json',history);save('environment_after_training.json',{d.metadata['Name']:d.version for d in md.distributions()})
