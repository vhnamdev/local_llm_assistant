"""Paired smoke quality/latency checks; same inputs and decoding for all three backends."""
import argparse
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np
import torch

from .detector import YoloDetector,DEFAULT_WEIGHTS
from .quantize import image_and_labels,digest


def matched_gt(pred,gt):
    used=set()
    for row in pred[np.argsort(-pred[:,4])]:
        best=None;best_iou=.5
        for i,obj in enumerate(gt):
            if i in used or obj[4]!=int(row[5]):continue
            lo=np.maximum(row[:2],obj[:2]);hi=np.minimum(row[2:4],obj[2:4])
            inter=np.maximum(hi-lo,0).prod()
            union=np.prod(row[2:4]-row[:2])+np.prod(obj[2:4]-obj[:2])-inter
            iou=inter/union if union>0 else 0
            if iou>=best_iou:best,best_iou=i,iou
        if best is not None:used.add(best)
    return used


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--build',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path)
    parser.add_argument('--limit',type=int,default=64)
    args=parser.parse_args()
    if args.report.exists():parser.error('Preserve previous benchmark evidence')
    if not 1<=args.limit<=64:parser.error('Limit must be1..64')
    plan=json.loads((args.build/'plan.json').read_text())
    export=json.loads((args.build/'export.json').read_text())
    if set(plan['calibration'])&set(plan['evaluation']):raise ValueError('Calibration/evaluation overlap')
    if digest(args.build/'plan.json')!=export['plan_sha256']:raise ValueError('Changed evaluation plan')
    if digest(DEFAULT_WEIGHTS)!=plan['source_weights_sha256']:raise ValueError('Source weights changed')
    for name,item in export['artifacts'].items():
        if digest(args.build/name)!=item['sha256']:raise ValueError(f'Changed model: {name}')
    for name in plan['evaluation'][:args.limit]:
        for rel in (f'images/train2017/{name}',f'labels/train2017/{Path(name).with_suffix(".txt")}'):
            path=args.data/rel;actual=digest(path) if path.is_file() else None
            if actual!=plan['files'][rel]:raise ValueError(f'Changed evaluation data: {rel}')
    cv2.setNumThreads(1);torch.set_num_threads(4)
    detectors={'torch_fp32':YoloDetector(), 'onnx_fp32':YoloDetector(args.build/'yolo26n.onnx'),
               'onnx_int8':YoloDetector(args.build/'yolo26n_int8.onnx')}
    first,_=image_and_labels(args.data,plan['evaluation'][0])
    for detector in detectors.values():
        for size in plan['sizes']:detector.detect(first,size)
    rows=[]
    for index,name in enumerate(plan['evaluation'][:args.limit]):
        frame,gt=image_and_labels(args.data,name)
        small=(gt[:,2]-gt[:,0])*(gt[:,3]-gt[:,1])/(720*1280)<.0025
        for size in plan['sizes']:
            order=list(detectors);order=order[index%3:]+order[:index%3]
            for method in order:
                detector=detectors[method];before=detector.network_calls
                start=time.monotonic();pred=detector.detect(frame,size);ms=1000*(time.monotonic()-start)
                assert detector.network_calls==before+1
                hits=matched_gt(pred,gt)
                rows.append({'image':name,'size':size,'method':method,'ms':ms,'predictions':len(pred),
                             'gt':len(gt),'tp':len(hits),'small_gt':int(small.sum()),'large_gt':int((~small).sum()),
                             'small_tp':sum(bool(small[i]) for i in hits),'large_tp':sum(not small[i] for i in hits),
                             'boxes':pred.tolist()})
        if (index+1)%8==0:print(f'{index+1}/{args.limit}',flush=True)
    summary={}
    for method in detectors:
        summary[method]={}
        for size in plan['sizes']:
            group=[r for r in rows if r['method']==method and r['size']==size]
            total=lambda key:sum(r[key] for r in group)
            ms=[r['ms'] for r in group]
            summary[method][str(size)]={'mean_ms':float(np.mean(ms)),'p95_ms':float(np.percentile(ms,95)),
                'recall':total('tp')/max(total('gt'),1),'precision':total('tp')/max(total('predictions'),1),
                'large_proxy_recall':total('large_tp')/max(total('large_gt'),1),
                'small_proxy_recall':total('small_tp')/max(total('small_gt'),1),
                'gt':total('gt'),'large_gt':total('large_gt'),'small_gt':total('small_gt')}
    gates={}
    for size in plan['sizes']:
        gates[str(size)]={}
        candidate=summary['onnx_int8'][str(size)]
        for baseline in ('torch_fp32','onnx_fp32'):
            reference=summary[baseline][str(size)]
            gates[str(size)][baseline]={key:100*(reference[key]-candidate[key]) for key in ('recall','precision','large_proxy_recall','small_proxy_recall')}
    result={'scope':plan['scope'],'host':platform.node(),'architecture':platform.machine(),
            'evaluation_images':args.limit,'threads':4,'summary':summary,'drop_pp':gates,
            'plan_sha256':digest(args.build/'plan.json'),'rows':rows}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'summary':summary,'drop_pp':gates},indent=2),flush=True)


if __name__=='__main__':main()
