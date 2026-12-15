"""Strict folder reader and template-driven Part 2 writer. No model dependencies."""
import base64, csv, io, json, math
from pathlib import Path
import numpy as np
from PIL import Image

SIZE = (256, 256)
EXT = {'.png','.jpg','.jpeg','.webp','.bmp'}
def folders(root):
    root = Path(root)
    result = {d.name:d for d in root.iterdir() if d.is_dir() and not d.name.startswith('.')}
    if not result: raise ValueError(f'No example folders directly under {root}')
    return result

def field(folder, name, mask=False):
    matches = [p for p in folder.iterdir() if p.stem.casefold()==name.casefold() and p.suffix.lower() in EXT]
    if len(matches)!=1: raise ValueError(f'{folder}: expected exactly one {name} image, found {matches}')
    with Image.open(matches[0]) as im:
        if im.size != SIZE: raise ValueError(f'{matches[0]}: {im.size} != {SIZE}; check coordinate frame')
        a = np.array(im.convert('L' if mask else 'RGB'))
    if mask:
        a = a > (0 if a.max()<=1 else 127)
        if not a.any(): raise ValueError(f'{matches[0]}: empty mask')
    return a

def inputs(folder):
    # MT deliberately absent from inference API.
    return field(folder,'S'),field(folder,'Sp'),field(folder,'MS',True),field(folder,'T')

def centroid(mask):
    y,x=np.nonzero(mask)
    if not len(x): raise ValueError('empty predicted mask')
    return float(x.mean()),float(y.mean())

def save_pred(root, key, im, point, mask):
    d=root/key; d.mkdir(parents=True,exist_ok=True)
    Image.fromarray(im).save(d/'image.png')
    Image.fromarray(mask.astype(np.uint8)*255).save(d/'mask.png')
    (d/'point.json').write_text(json.dumps(dict(zip(('x','y'),point))))

def read_template(path, overrides):
    csv.field_size_limit(16*1024*1024)
    with open(path,newline='',encoding='utf-8-sig') as f:
        r=csv.DictReader(f); cols=r.fieldnames or []
        aliases=[('id','example_id','test_id'),('x','pred_x','point_x'),('y','pred_y','point_y'),
                 ('image','image_base64','image_b64','edited_image','png_base64','image_png_base64','image_png_b64')]
        if len(set(cols))!=4 or len(cols)!=4: raise ValueError(f'Expected four Part 2 columns, got {cols}; inspect official format.')
        names=overrides.split(',') if overrides else [next((c for c in cols if c.strip().lower() in a),None) for a in aliases]
        if len(names)!=4 or set(names)!=set(cols): raise ValueError(f'Use --columns ID,X,Y,IMAGE with exact header names from {cols}')
        ids=[row[names[0]] for row in r]
    if not ids or len(ids)!=len(set(ids)) or any(not k or k in {".",".."} or Path(k).name!=k for k in ids):
        raise ValueError('Invalid, duplicate or empty template IDs')
    return cols,names,ids

def folder_schema(ids, columns=None):
    """When no sample exists use sorted folder IDs and explicit id,x,y,image semantics."""
    ids=sorted(ids)
    cols=(columns or 'id,x,y,image').split(',')
    if len(cols)!=4 or len(set(cols))!=4 or any(not c.strip() for c in cols):
        raise ValueError('Expected four distinct field names in ID,X,Y,IMAGE order')
    if not ids or len(set(ids))!=len(ids) or any(not k or k in {'.','..'} or Path(k).name!=k for k in ids):
        raise ValueError('Invalid folder IDs')
    return cols,cols,ids

def write_csv(dest, template, pred):
    cols,(ic,xc,yc,pc),ids=template
    tmp=dest.with_suffix('.partial.csv')
    try:
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
            for k in ids:
                d=pred/k; p=json.loads((d/'point.json').read_text())
                if not all(math.isfinite(p[c]) and 0<=p[c]<=255 for c in ('x','y')): raise ValueError(k+': invalid point')
                blob=(d/'image.png').read_bytes()
                with Image.open(io.BytesIO(blob)) as img:
                    if (img.size,img.format,img.mode)!=(SIZE,'PNG','RGB'): raise ValueError(k+': invalid output image')
                    img.load()
                w.writerow({ic:k,xc:p['x'],yc:p['y'],pc:base64.b64encode(blob).decode('ascii')})
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
