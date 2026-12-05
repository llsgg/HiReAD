"""Secondary threshold-independent check within patches low on all three segments."""
import json
from pathlib import Path
import numpy as np
import cv2
from evaluate import HERE, aligned_mask, write_csv


def weighted_ap(scores, pos, neg):
    order = np.argsort(-scores, kind='stable')
    scores, pos, neg = scores[order], pos[order], neg[order]
    last = np.r_[scores[1:] != scores[:-1], True]
    tp, fp = pos.cumsum()[last], neg.cumsum()[last]
    if not tp[-1]:
        return float('nan')
    return 100*np.diff(np.r_[0,tp]).dot(tp/(tp+fp))/tp[-1]


def main():
    rows = []
    for p in sorted((HERE/'outputs').glob('*/*/manifest.json')):
        m = json.loads(p.read_text())
        q95 = np.array(m['normal_q95'])[2:,None,None]
        js, ss, ps = [], [], []
        with np.load(p.parent/'maps.npz') as maps:
            for r in m['images']:
                scores = maps[r['key']]
                low = (scores[2:] <= q95).all(0)
                h,w = low.shape
                mask = aligned_mask(r,(h,w))
                pos = mask.reshape(h,14,w,14).sum((1,3),dtype=np.int64)
                ps.append(pos[low]); js.append(scores[0][low]); ss.append(scores[1][low])
        pos = np.concatenate(ps)
        neg = 196-pos
        j = weighted_ap(np.concatenate(js),pos,neg)
        s = weighted_ap(np.concatenate(ss),pos,neg)
        rows.append(dict(dataset=m['dataset'], category=m['category'],
                         candidate_pixels=int(len(pos)*196), candidate_defect_pixels=int(pos.sum()),
                         prevalence_pct=float(100*pos.sum()/(len(pos)*196)),
                         joint_ap=j,separate_ap=s,delta_ap=j-s))
    assert len(rows)==27
    write_csv(HERE/'conditional_by_class.csv',rows)


if __name__=='__main__':
    cv2.setNumThreads(1)
    main()
