from pathlib import Path, PurePosixPath
from zipfile import ZipFile, is_zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from PIL import Image
from io import BytesIO
import hashlib, json, random
ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/'data'/'dataset.zip'
MANIFEST=ROOT/'data'/'dataset_split.json'
SIZE=(64,64)
@lru_cache(maxsize=1)
def load_data(archive=ARCHIVE):
    rows,errors=[],[]
    if not archive.exists(): return rows,errors
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            p=PurePosixPath(name)
            if p.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp','.webp'} or '__MACOSX' in p.parts or p.name.startswith('._'): continue
            try:
                with Image.open(BytesIO(z.read(name))) as im:
                    w,h=im.size; mode=im.mode; rgb=im.convert('RGB')
                    digest=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                group=p.parent.name
                if len(p.parts)>2 and p.parts[-3].lower()=='captured': group='Captured '+group
                if group.lower()=='verticle': group='Vertical'
                rows.append(dict(path=name,group=group,width=w,height=h,mode=mode,digest=digest))
            except Exception as e: errors.append(dict(path=name,error=str(e)))
    return rows,errors
def preprocess(raw):
    with Image.open(BytesIO(raw)) as im: return im.convert('RGB').resize(SIZE,Image.Resampling.BILINEAR)
def prepare(archive=ARCHIVE, save=True):
    rows,errors=load_data(archive)
    unique={}; conflicts=set()
    for r in rows:
        h=r['digest']
        if h in unique and unique[h]['group']!=r['group']: conflicts.add(h)
        unique.setdefault(h,r)
    groups=defaultdict(list)
    for h,r in unique.items():
        if h not in conflicts: groups[r['group']].append(r)
    m=dict(classes=sorted(groups),train=[],validation=[],test=[])
    rng=random.Random(42)
    for c in m['classes']:
        a=groups[c]; rng.shuffle(a); n=len(a)
        if n<3: raise ValueError(f'{c}: at least 3 unique images required')
        t=min(n-2,max(1,int(n*.7))); v=min(n-t-1,max(1,round(n*.15)))
        for k,items in [('train',a[:t]),('validation',a[t:t+v]),('test',a[t+v:])]: m[k].extend(items)
    if len(groups)<2: raise ValueError('At least two classes required')
    m['dataset_path']='data/dataset.zip'; m['seed']=42
    if save:
        MANIFEST.parent.mkdir(exist_ok=True); MANIFEST.write_text(json.dumps(m,indent=2))
    return m
def summary():
    rows,errors=load_data()
    return dict(total=len(rows),groups=sorted(Counter(r['group'] for r in rows).items()),modes=sorted(Counter(r['mode'] for r in rows).items()),errors=errors,duplicates=len(rows)-len({r['digest'] for r in rows}),size=SIZE)
if __name__=='__main__':
    if not ARCHIVE.exists():
        from tkinter import Tk,filedialog
        import shutil
        win=Tk();win.withdraw(); path=filedialog.askopenfilename(filetypes=[('ZIP dataset','*.zip')]);win.destroy()
        if not path or not is_zipfile(path): raise SystemExit('Select a valid ZIP')
        ARCHIVE.parent.mkdir(exist_ok=True); shutil.copyfile(path,ARCHIVE)
    m=prepare();print(summary());print({k:len(m[k]) for k in ('train','validation','test')})
