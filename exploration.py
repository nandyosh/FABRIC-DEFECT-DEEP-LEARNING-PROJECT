"""Descriptive EDA on readable image inventory, before deduplication."""
from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from load_data import ARCHIVE, load_data, preprocess
OUT = Path(__file__).resolve().parent / 'static' / 'charts' / 'eda'

@lru_cache(maxsize=1)
def explore():
    rows, errors = load_data()
    counts = Counter(r['group'] for r in rows)
    dimensions = Counter((r['width'], r['height']) for r in rows)
    modes = Counter(r['mode'] for r in rows)
    d = dict(total=len(rows), groups=sorted(counts.items()), dimensions=dimensions.most_common(), modes=sorted(modes.items()), charts=[], samples=[], duplicates=len(rows)-len({r['digest'] for r in rows}), corrupt=len(errors))
    if not rows:
        return d
    OUT.mkdir(parents=True, exist_ok=True)
    rgb = np.zeros((3,256),dtype=np.int64); gray=np.zeros(256,dtype=np.int64)
    brightness=[]; sums={}; seen=Counter()
    with ZipFile(ARCHIVE) as z:
        for i,r in enumerate(rows):
            c=r['group']; im=preprocess(z.read(r['path'])); a=np.asarray(im)
            for k in range(3): rgb[k]+=np.bincount(a[:,:,k].ravel(),minlength=256)
            g=np.asarray(im.convert('L')); gray+=np.bincount(g.ravel(),minlength=256); brightness.append(float(g.mean()))
            sums[c]=sums.get(c,0)+a.astype(np.float64)
            if seen[c]<3: d['samples'].append(dict(index=i,group=c))
            seen[c]+=1
    def save(fig, name, title):
        fig.tight_layout(); fig.savefig(OUT/(name+'.png'),dpi=130); plt.close(fig)
        d['charts'].append(dict(title=title,file='charts/eda/'+name+'.png'))
    def bar(labels,values,name,title,xlabel):
        fig,ax=plt.subplots(figsize=(9,max(3,len(labels)*.35)))
        ax.barh(labels,values,color='#2563EB'); ax.set(title=title,xlabel=xlabel); ax.grid(axis='x',alpha=.2); save(fig,name,title)
    names=sorted(counts)
    bar(names,[counts[c] for c in names],'class_distribution','Class distribution','Images')
    bar(names,[100*counts[c]/len(rows) for c in names],'class_percentage','Class percentage distribution','Percent')
    fig,ax=plt.subplots();
    for k,c in enumerate(['red','green','blue']): ax.plot(rgb[k],color=c,label=c.upper())
    ax.set(title='RGB histogram (64 x 64)',xlabel='Intensity',ylabel='Pixel count'); ax.legend(); save(fig,'rgb_histogram','RGB histogram')
    fig,ax=plt.subplots(); ax.plot(gray,color='#475569'); ax.set(title='Grayscale histogram',xlabel='Intensity',ylabel='Pixel count'); save(fig,'grayscale_histogram','Grayscale histogram')
    fig,ax=plt.subplots(); xy=np.array(list(dimensions)); ax.scatter(xy[:,0],xy[:,1],s=[10+5*np.sqrt(n) for n in dimensions.values()],color='#2563EB'); ax.set(title='Original image dimensions',xlabel='Width (pixels)',ylabel='Height (pixels)'); save(fig,'dimensions','Image dimensions')
    bar(sorted(modes),[modes[c] for c in sorted(modes)],'color_modes','Original image colour modes','Images')
    fig,ax=plt.subplots(); ax.hist(brightness,bins=25,color='#2563EB'); ax.set(title='Mean image brightness',xlabel='Grayscale intensity',ylabel='Images'); save(fig,'brightness','Brightness distribution')
    fig,ax=plt.subplots(); ax.plot(np.arange(256)/255,rgb.sum(axis=0),color='#2563EB'); ax.set(title='Normalized pixel distribution',xlabel='Intensity scaled to [0, 1]',ylabel='Pixel count'); save(fig,'normalization','Normalization analysis')
    fig,axes=plt.subplots((len(names)+2)//3,3,figsize=(10,3*((len(names)+2)//3)),squeeze=False)
    for ax in axes.flat: ax.axis('off')
    for ax,c in zip(axes.flat,names): ax.imshow((sums[c]/counts[c]).astype(np.uint8)); ax.set_title(c)
    save(fig,'average_images','Average class images')
    d['mean_brightness']=round(float(np.mean(brightness)),2)
    return d

if __name__=='__main__':
    d=explore()
    print('EXPLORATORY DATA ANALYSIS')
    for k in ('total','groups','dimensions','modes','duplicates','corrupt','mean_brightness'):
        print(k,':',d.get(k,'N/A'))
    print('Generated charts:',len(d['charts']), 'Location:',OUT)
