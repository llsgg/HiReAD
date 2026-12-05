"""Render an explicitly selected strict hit and a normal-image false alarm."""
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluate import HERE, align, aligned_mask, events


def select():
    rows = []
    for f in sorted((HERE/'outputs').glob('*/*/by_image.csv')):
        with f.open() as file:
            for r in csv.DictReader(file):
                rows.append((f.parent, r))
    hits = [(p,r) for p,r in rows if int(r['strict_defect_pixels']) > 0]
    normal = [(p,r) for p,r in rows if Path(r['image']).parent.name=='good' and int(r['strict_pixels']) > 0]
    cases = []
    if hits:
        cases.append(('Largest true overlap', *max(hits, key=lambda v:int(v[1]['strict_defect_pixels']))))
    if normal:
        cases.append(('Largest normal-image alert', *max(normal, key=lambda v:int(v[1]['strict_pixels']))))
    return cases


if __name__=='__main__':
    cases = select()
    if cases:
        fig, axes = plt.subplots(len(cases),5,figsize=(12.7, 3.0*len(cases)),squeeze=False,layout='constrained')
        details = []
        for ax, (title, folder, row) in zip(axes,cases):
            meta=json.loads((folder/'manifest.json').read_text())
            rec=next(r for r in meta['images'] if r['image']==row['image'])
            with np.load(folder/'maps.npz') as data:
                a=data[rec['key']]
            q99=np.array(meta['normal_q99'])
            q95=np.array(meta['normal_q95'])
            strict=events(a,q95,q99)['strict']
            mask=aligned_mask(rec,strict.shape)
            img=cv2.cvtColor(cv2.imread(rec['image']),cv2.COLOR_BGR2RGB)
            img=align(img,rec['original_wh'],strict.shape,cv2.INTER_CUBIC)
            ax[0].imshow(img)
            ax[1].imshow(mask,cmap='gray',vmin=0,vmax=1)
            for i,b in enumerate([a[0]/q99[0],(a[2:]/q95[2:,None,None]).max(0)]):
                ax[i+2].imshow(b,cmap='inferno',vmin=0,vmax=2,interpolation='nearest',aspect=img.shape[0]*b.shape[1]/(img.shape[1]*b.shape[0]))
            ax[4].imshow(img)
            overlay=np.zeros((*mask.shape,4),dtype=np.float32)
            overlay[np.repeat(np.repeat(strict,14,0),14,1)] = [1,.12,.12,.78]
            ax[4].imshow(overlay)
            for axt in ax: axt.set_xticks([]); axt.set_yticks([])
            ax[0].set_ylabel(title+'\n'+folder.name+' / '+Path(rec['image']).name)
            ax[4].set_xlabel(f"{int(row['strict_defect_pixels'])} defect pixels / {int(row['strict_pixels'])} flagged")
            details.append(dict(selection=title, **row))
        for ax,title in zip(axes[0],['Input','Ground truth','Joint / normal Q99','Max segment / Q95','Strict alerts']):
            ax.set_title(title)
        fig.savefig(HERE/'examples.png',dpi=160)
        plt.close(fig)
        (HERE/'examples.json').write_text(json.dumps(details,indent=2))
