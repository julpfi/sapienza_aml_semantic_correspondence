
import sys,json,time,csv,shutil
from pathlib import Path
import torch,numpy as np
from PIL import Image
from io_part2 import inputs,save_pred
from part2 import edit as team, metric as met
MODEL='black-forest-labs/FLUX.2-klein-4B'
REV='e7b7dc27f91deacad38e78976d1f2b499d76a294'
VIS='Edit image 1 only. Image 2 is the before example and image 3 is the after example. Apply only the change from image 2 to image 3 to the corresponding part of image 1. Preserve the object identity, shape, pose, composition and background of image 1. Return only the edited first image, not a collage.'
PAIR='Edit image 1 only. Match the appearance of the corresponding part in image 2, including its color, texture and material. Preserve the geometry, object identity, pose, composition and background of image 1. Return only the edited first image, not a collage.'
MODES=['3img_crop','3img_full']
def paired_seed(seed,name,k):
    return team.example_seed(seed,2 if name=='1img_crop' else int(name.endswith('_full')),k)
def read(k,c):
    s,sp,m,t=inputs(Path(c['data'])/k)
    return Image.fromarray(s),Image.fromarray(sp),m,Image.fromarray(t)

def put(path,obj):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(obj,indent=1))
    temp.replace(path)

def compose(out,t,box,m):
    if box:
        a,b,x,y=box
        z=t.copy()
        z.paste(out.resize((x-a,y-b),Image.Resampling.BICUBIC),(a,b))
    else:z=out.resize((256,256),Image.Resampling.BICUBIC)
    return met.composite_with_background(z,t,m,feather_px=0. if m.mean()<.03 else 1.5,
                                          outward_px=0 if m.mean()>.25 else 2)


def views(k,d,c,name):
    s,sp,ms,t=read(k,c)
    m=met.load_mask(d/'mask.png')
    framing='3img_'+name.split('_')[-1]
    refs,_,box=team._QwenImageEditEditor.prepare_mode_inputs(s,sp,ms,t,m,framing,source_desc='')
    refs=[im.convert('RGB').resize((c['size'],)*2,Image.Resampling.LANCZOS) for im in refs]
    return refs,box,t,m

def prepare(k,d,c,name):
    (s,sp,target),box,t,m=views(k,d,c,name)
    if name.startswith('3img'):refs,prompt=[target,s,sp],VIS
    elif name.startswith('2img'):refs,prompt=[target,sp],PAIR
    else:
        desc=json.loads(Path(c['prompts']).read_text())[k]['edit_instruction']
        refs,prompt=[target],'Edit this image: '+desc+' Preserve all other details and geometry.'
    return refs,box,t,m,prompt

def dtype():
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

@torch.inference_mode()
def encode(todo,c):
    from transformers import Qwen3ForCausalLM,Qwen2TokenizerFast
    from diffusers import Flux2KleinPipeline
    job=Path(c['job'])
    rev=job/'revision.txt'
    rev.write_text(REV)
    kw=dict(revision=rev.read_text())
    prompts={prepare(k,d,c,n)[-1] for k,d in todo for n in MODES}
    file=job/'conditions.pt'
    bank=torch.load(file,map_location='cpu',weights_only=True) if file.exists() else {}
    if prompts.issubset(bank):return
    tok=Qwen2TokenizerFast.from_pretrained(MODEL,subfolder='tokenizer',**kw)
    enc=Qwen3ForCausalLM.from_pretrained(MODEL,subfolder='text_encoder',dtype=dtype(),**kw).eval().to('cuda')
    for prompt in sorted(prompts-set(bank)):
        vec=Flux2KleinPipeline._get_qwen3_prompt_embeds(enc,tok,prompt,device=torch.device('cuda'))
        if not torch.isfinite(vec).all():raise FloatingPointError('Nonfinite Klein text features; try BF16 GPU')
        bank[prompt]=vec.cpu()
    torch.save(bank,job/'tmp.pt');(job/'tmp.pt').replace(file)
    print('Cached prompts:',len(bank),'| revision:',kw['revision'])

import math,contextlib
import torch.nn.functional as F
from io_part2 import centroid,field

def locate(todo,c):
    from localizer_dino import DinoLocalizer
    from transformers import Dinov2Model
    from types import SimpleNamespace
    class Adapter:
        def __init__(self):
            self.net=Dinov2Model.from_pretrained('facebook/dinov2-base').eval().requires_grad_(False).to('cuda')
            self.blocks=self.net.encoder.layer
        def get_intermediate_layers(self,x,**kw):
            y=self.net(pixel_values=x).last_hidden_state[:,1:]
            return [y.transpose(1,2).reshape(1,-1,60,60)]
    loc=DinoLocalizer.__new__(DinoLocalizer)
    loc.device=torch.device('cuda');loc.size=840;loc.model=Adapter()
    for k,d in todo:
        s,_,ms,t=inputs(Path(c['data'])/k)
        h=loc.heat(s,ms,t)
        assert np.isfinite(h).all()
        m=h>0
        if not m.any():m=h>=np.quantile(h,.995)
        x,y=centroid(m)
        Image.fromarray(m.astype('uint8')*255).save(d/'mask.png')
        put(d/'point.json',dict(x=x,y=y))
        print(k,'predicted area %.3f%%'%(100*m.mean()))

def region(mask,square):
    y,x=np.where(mask);pad=8 if square else 0
    a,b=max(0,int(x.min())-pad),max(0,int(y.min())-pad)
    u,v=min(256,int(x.max())+pad+1),min(256,int(y.max())+pad+1)
    return a,b,u,v

def clip_input(im,mask,square=True):
    a,b,u,v=region(mask,square)
    m=torch.as_tensor(mask,device=im.device)[None,None]
    z=torch.where(m,im,128/255.)[:,:,b:v,a:u]
    h,w=v-b,u-a
    if square:
        hpad,wpad=max(w-h,0),max(h-w,0)
        z=F.pad(z,(wpad//2,wpad-wpad//2,hpad//2,hpad-hpad//2),value=128/255.)
        size=(224,224)
    else:size=(int(224*h/min(h,w)),int(224*w/min(h,w)))
    z=F.interpolate(z,size=size,mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
    i,j=(size[0]-224)//2,(size[1]-224)//2
    z=z[:,:,i:i+224,j:j+224]
    def rgb(vals):return z.new_tensor(vals).view(1,3,1,1)
    return (z-rgb([.48145466,.4578275,.40821073]))/rgb([.26862954,.26130258,.27577711])

def embed(model,x):
    return F.normalize(model(pixel_values=x).image_embeds.float(),dim=-1)

def tensor(im,device):
    return torch.tensor(np.array(im),device=device).permute(2,0,1)[None].float()/255

class Guide:
    def __init__(self,p,model,source,after,ms,t,m,box,strength,offload):
        self.p,self.model,self.m,self.strength,self.offload=p,model,m,strength,offload
        device=next(model.parameters()).device
        self.t=tensor(t,device)
        self.box=box or (0,0,256,256)
        a,b,u,v=self.box
        self.support=torch.tensor(m[b:v,a:u].copy(),device=device)[None,None].float()
        with torch.no_grad():
            vec=embed(model,torch.cat([clip_input(tensor(x,device),ma) for x,ma in [(source,ms),(after,ms),(t,m)]]))
            self.ds,self.base=vec[1]-vec[0],vec[2]
        self.trace=[]
        self.calls=0

    def objective(self,packed):
        n=math.isqrt(packed.shape[1])
        assert n*n==packed.shape[1]
        vae=self.p.vae
        grid=packed.transpose(1,2).reshape(1,-1,n,n)
        std=(vae.bn.running_var+vae.config.batch_norm_eps).sqrt()
        z=self.p._unpatchify_latents(grid*std[None,:,None,None]+vae.bn.running_mean[None,:,None,None])
        rgb=(vae.decode(z,return_dict=False)[0]/2+.5).clamp(0,1)
        a,b,u,v=self.box
        patch=F.interpolate(rgb,(v-b,u-a),mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
        view=F.pad(patch,(a,256-u,b,256-v))
        dt=embed(self.model,clip_input(view,self.m))[0]-self.base
        ns,nt=self.ds.norm(),dt.norm()
        # Signed version of E; retain a useful gradient even on the negative-cosine side.
        return (dt@self.ds)/(ns.clamp_min(1e-6)*torch.maximum(ns,nt).clamp_min(1e-6))

    def correct(self,x0,step,sigma,idx):
        if self.ds.norm().item()<=1e-6:
            self.trace.append(dict(step=idx+1,status='zero source',rms=0.))
            return step
        with torch.enable_grad():
            z=x0.detach().float().requires_grad_(True)
            ctx=torch.autograd.graph.save_on_cpu(pin_memory=True) if self.offload and z.is_cuda else contextlib.nullcontext()
            with ctx:val=self.objective(z)
            g=torch.autograd.grad(val,z)[0]
        if not torch.isfinite(g).all() or not torch.isfinite(val):raise FloatingPointError('Nonfinite guidance')
        n=math.isqrt(g.shape[1])
        support=F.adaptive_max_pool2d(self.support,(n,n))
        spatial=g.transpose(1,2).reshape(1,-1,n,n)
        smooth=F.avg_pool2d(spatial,3,1,1,count_include_pad=False)
        g=(smooth*support).flatten(2).transpose(1,2)
        denom=(support.sum()*g.shape[-1]).clamp_min(1)
        rms=(g.square().sum()/denom).sqrt()
        delta=self.strength*(g/rms.clamp_min(1e-9)).clamp(-3,3)
        result=(step.float()+delta).to(step.dtype)
        applied=((result.float()-step.float()).square().sum()/denom).sqrt().item()
        self.trace.append(dict(step=idx+1,sigma=float(sigma),signed_E=val.item(),grad_rms=rms.item(),rms=applied,status='ok' if applied else 'zero update'))
        return result

    @contextlib.contextmanager
    def hook(self):
        sch=self.p.scheduler
        native=sch.step
        def guided(v,t,x,**kw):
            i=self.calls;self.calls+=1
            assert kw.get('return_dict') is False
            nxt=native(v,t,x,**kw)[0]
            assert sch.step_index==i+1
            if i not in (1,2) or self.strength==0:return (nxt,)
            sigma=sch.sigmas[i].to(x.device)
            return (self.correct(x.float()-sigma*v.detach().float(),nxt,sigma,i),)
        sch.step=guided
        try:yield
        finally:sch.step=native

def vision(device):
    from transformers import CLIPVisionModelWithProjection
    return CLIPVisionModelWithProjection.from_pretrained(met.CLIP_MODEL_ID).requires_grad_(False).eval().to(device)

@torch.no_grad()
def edit(todo,c):
    from diffusers import Flux2KleinPipeline,Flux2Transformer2DModel,AutoencoderKLFlux2,FlowMatchEulerDiscreteScheduler
    job=Path(c['job'])
    bank=torch.load(job/'conditions.pt',map_location='cpu',weights_only=True)
    dt=dtype()
    tr=Flux2Transformer2DModel.from_pretrained(MODEL,subfolder='transformer',torch_dtype=dt,revision=REV).eval().requires_grad_(False)
    vae=AutoencoderKLFlux2.from_pretrained(MODEL,subfolder='vae',torch_dtype=torch.float32,revision=REV).eval().requires_grad_(False)
    sch=FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL,subfolder='scheduler',revision=REV)
    p=Flux2KleinPipeline(scheduler=sch,vae=vae,text_encoder=None,tokenizer=None,transformer=tr,is_distilled=True).to('cuda')
    p.set_progress_bar_config(disable=True)
    clip=vision('cuda')
    for k,d in todo:
        s,sp,ms,t=read(k,c)
        for arm in MODES:
            refs,box,t,m,prompt=prepare(k,d,c,arm)
            seed=paired_seed(c['seed'],arm,k)
            if all((d/(arm+suffix)).exists() for suffix in ['.png','.json','_raw.png']):continue
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            guide=Guide(p,clip,s,sp,ms,t,m,box,c['strength'],c['offload'])
            with (guide.hook() if guide else contextlib.nullcontext()):
                out=p(image=refs,prompt_embeds=bank[prompt].to('cuda',dt),height=c['size'],width=c['size'],
                      guidance_scale=1.,num_inference_steps=4,generator=torch.Generator('cpu').manual_seed(seed),output_type='latent').images
            if guide:assert guide.calls==4 and len(guide.trace)==2
            px=vae.decode(out.float(),return_dict=False)[0]
            if not torch.isfinite(px).all():raise FloatingPointError(k+' nonfinite output')
            im=p.image_processor.postprocess(px,output_type='pil')[0].convert('RGB')
            if np.asarray(im).std()<.5:raise ValueError(k+' flat output')
            im.save(d/(arm+'_raw.png'))
            compose(im,t,box,m).save(d/(arm+'.png'))
            torch.cuda.synchronize()
            raw=np.float32(im)
            mt,ma,mb=[float(abs(raw-np.float32(x)).mean()) for x in refs]
            info=dict(id=k,arm=arm,seed=seed,box=box,seconds=time.perf_counter()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                dtype=str(dt),copy_ratio=mt/max(min(ma,mb),1e-6),trace=guide.trace if guide else [])
            put(d/(arm+'.json'),info)
            print(k,arm,round(info['seconds'],1),'s',round(info['peak_GiB'],2),'GiB',info['trace'],flush=True)
        put(d/'done.json',dict(id=k))
