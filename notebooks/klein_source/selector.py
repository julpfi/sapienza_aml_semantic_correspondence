import csv,json,sys,hashlib,zipfile,io,base64
from pathlib import Path
from collections import Counter
import numpy as np, torch
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
from part2 import metric as met
from io_part2 import inputs,centroid,field

def point(p):
    xy=tuple(float(p[j]) for j in ('x','y'))
    if not all(0<=v<=255 for v in xy):raise ValueError(p)
    return xy

def index(spec,ids):
    path=Path(spec)
    if path.is_file() and path.suffix.lower()=='.csv':
        met.validate_submission(path,DATA.parent)
        with path.open(newline='') as f:
            rows={r['id']:r for r in csv.DictReader(f)}
        def get(k):
            r=rows[k]
            if not base64.b64decode(r['image']).startswith(bytes.fromhex('89504e470d0a1a0a')):raise ValueError(k+' not PNG')
            return met.decode_png(r['image']),point(r)
        return get
    def get(k):
        d=path/k
        pt=d/'point.json'
        return met.load_rgb(d/'image.png'),point(json.loads(pt.read_text())) if pt.exists() else None
    for k in ids:
        if not (path/k/'image.png').is_file():raise FileNotFoundError(path/k/'image.png')
    return get

def variants(pool,t,m,compose):
    seen=set()
    for name,im in pool:
        ims=[('original',im)]
        if compose:
            ims.extend([('rim',met.composite_with_background(im,t,m,outward_px=2)),
                        ('soft',met.composite_with_background(im,t,m,feather_px=2.))])
        for label,pic in ims:
            h=hashlib.sha256(pic.tobytes()).hexdigest()
            if h in seen:continue
            seen.add(h)
            yield name,label,pic,h

def rank(ev,k,source,t,m,items):
    ds=ev.source_delta(*source)
    masks=[(m,2.)]
    small=binary_erosion(m,iterations=2)
    if small.sum()>=max(8,.35*m.sum()):masks.append((small,1.))
    masks.append((met.dilate_mask(m,2),1.))
    pics=[a[2] for a in items]
    values=[]
    for mask,w in masks:
        crops=[met.masked_gray_crop(im,mask,pad=8) for im in [t]+pics]
        emb=np.concatenate([ev.clip_embed_batch(crops[i:i+16]) for i in range(0,len(crops),16)])
        edits=[met.clip_edit_score_from_deltas(ds,v-emb[0]) for v in emb[1:]]
        bg=[ev.background_preservation_score(t,im,mask)[0] for im in pics]
        values.append(np.array([edits,bg]))
    E,B=np.average(values,axis=0,weights=[w for _,w in masks])
    score=.5*E+.2*B
    if not np.isfinite(score).all():raise ValueError(k+' invalid scores')
    best=int(score.argmax())
    win=best if score[best]-score[0]>C['margin'] else 0
    rows=[dict(id=k,model=a,variant=b,sha256=h,E_center=values[0][0,i],B_center=values[0][1,i],
        E_proxy=E[i],B_proxy=B[i],proxy=score[i],gain_vs_first=score[i]-score[0],
        selected=int(i==win),mask_area=m.mean()) for i,(a,b,_,h) in enumerate(items)]
    return win,rows

def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(ev,ids,providers):
    rows=[];wins=[];panels=[];out=JOB/'predictions'
    for k in ids:
        d=WORK/k
        s,sp,ms,t=inputs(DATA/k)
        s,sp,t=map(Image.fromarray,(s,sp,t))
        m=field(d,'mask',True)
        pool=[];xy=None
        for name,get in providers.items():
            im,pt=get(k)
            if not pool:xy=pt
            pool.append((name,im))
        if C['generate']:
            for arm in ('3img_crop','3img_full'):pool.append(('klein_'+arm,met.load_rgb(d/(arm+'.png'))))
        if xy is None or not C['keep']:
            xy=point(json.loads((d/'point.json').read_text())) if (d/'point.json').exists() else centroid(m)
        items=list(variants(pool,t,m,C['compose']))
        i,rr=rank(ev,k,(s,sp,ms),t,m,items)
        name,label,im,_=items[i]
        dest=out/k;dest.mkdir(parents=True,exist_ok=True)
        im.save(dest/'image.png')
        (dest/'point.json').write_text(json.dumps(dict(zip(('x','y'),xy))))
        rows+=rr;wins.append(dict(rr[i],x=xy[0],y=xy[1],changed=int(i!=0)))
        print(k,name,label,'proxy delta %+.4f'%rr[i]['gain_vs_first'])
        panel=Image.new('RGB',(6*160,184),'white')
        ImageDraw.Draw(panel).text((3,3),k+' | S / Sp / T / mask / first / selected: '+name+' '+label,fill='black')
        for j,pic in enumerate([s,sp,t,Image.fromarray(m.astype('uint8')*255),items[0][2],im]):
            panel.paste(pic.resize((160,160)),(160*j,24))
        panels.append(panel)
    write(JOB/'scores.csv',rows);write(JOB/'winners.csv',wins)
    summary=dict(ids=len(ids),candidates=len(rows),changed=sum(w['changed'] for w in wins),
                 winners=Counter(w['model'] for w in wins),variants=Counter(w['variant'] for w in wins))
    if not C['pilot']:
        tmp=JOB/'candidate.csv'
        met.build_submission(out,DATA.parent,tmp)
        summary['validation']=met.validate_submission(tmp,DATA.parent)
        with tmp.open(newline='') as f:
            for r,w in zip(csv.DictReader(f),wins):
                assert r['id']==w['id'] and hashlib.sha256(met.decode_png(r['image']).tobytes()).hexdigest()==w['sha256']
        import shutil
        partial=HOME/'.submission.csv.partial'
        shutil.copyfile(tmp,partial)
        if partial.read_bytes()!=tmp.read_bytes():raise IOError('Submission copy mismatch')
        partial.replace(HOME/'submission.csv')
    print(summary)
    with zipfile.ZipFile(HOME/'selector_audit.zip','w',compression=8) as z:
        z.writestr('summary.json',json.dumps(summary,indent=2))
        z.writestr('config.json',json.dumps(C,indent=2))
        for f in ['scores.csv','winners.csv']:z.write(JOB/f,f)
        for j in range(0,len(ids),6):
            group=panels[j:j+6]
            sheet=Image.new('RGB',(960,184*len(group)))
            for a,panel in enumerate(group):sheet.paste(panel,(0,184*a))
            buf=io.BytesIO();sheet.save(buf,'JPEG',quality=92)
            z.writestr('comparison_%02d.jpg'%(j//6+1),buf.getvalue())
        for k in ids:
            for f in (WORK/k).glob('*'):
                if f.suffix in ('.png','.json') and '_raw' not in f.name:z.write(f,'cache/'+k+'/'+f.name)

def main(stage,c):
    global C,DATA,JOB,WORK,HOME
    C=c;DATA=Path(c['data']);JOB=Path(c['job']);WORK=JOB/'cache';HOME=Path(c['home'])
    ids=c['ids'];todo=[(k,WORK/k) for k in ids]
    for k,d in todo:d.mkdir(exist_ok=True,parents=True)
    if stage=='check':
        for name,path in c['sources'].items():
            get=index(path,ids)
            for k in ids:get(k)
        print('Validated inputs:',list(c['sources']))
    elif stage=='locate':
        import klein
        missing=[(k,d) for k,d in todo if not (d/'mask.png').exists() or not (d/'point.json').exists()]
        if missing:klein.locate(missing,c)
    elif stage in ('encode','edit'):
        import klein
        getattr(klein,stage)(todo,c)
    elif stage=='rank':
        run(met.Part2Evaluator(device=c.get('device','cuda'),clip_model_id=c.get('clip',met.CLIP_MODEL_ID)),ids,
            {n:index(p,ids) for n,p in c['sources'].items()})

if __name__=='__main__':main(sys.argv[1],json.loads(Path(sys.argv[2]).read_text()))
