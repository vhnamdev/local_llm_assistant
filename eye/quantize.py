"""PC-only static INT8 calibration. Runtime input/output and decoding stay FP32."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from .detector import DEFAULT_WEIGHTS,prepare_image


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_and_labels(data,name):
    raw=cv2.imread(str(data/'images/train2017'/name))
    if raw is None:raise ValueError(f'Unreadable calibration/evaluation image: {name}')
    h,w=raw.shape[:2];scale=min(1280/w,720/h);nw,nh=round(w*scale),round(h*scale)
    x,y=(1280-nw)//2,(720-nh)//2;frame=np.full((720,1280,3),114,np.uint8)
    frame[y:y+nh,x:x+nw]=cv2.resize(raw,(nw,nh));gt=[]
    label=data/'labels/train2017'/Path(name).with_suffix('.txt')
    # COCO128 omits label files for background images; the plan records that absence.
    for line in (label.read_text().splitlines() if label.is_file() else []):
        c,cx,cy,bw,bh=map(float,line.split())
        gt.append([(cx-bw/2)*nw+x,(cy-bh/2)*nh+y,(cx+bw/2)*nw+x,(cy+bh/2)*nh+y,int(c)])
    return frame,np.asarray(gt).reshape(-1,5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--keep-head-fp32',action='store_true',help='Keep YOLO26 detection head in FP32')
    args=parser.parse_args()
    if args.out.exists():parser.error('Preserve existing exports; choose a new output directory')
    paths=sorted((args.data/'images/train2017').glob('*.jpg'))
    if len(paths)!=128:raise ValueError('Expected the128 fixed COCO smoke images')
    names=[p.name for p in paths];np.random.default_rng(42).shuffle(names)
    plan={'scope':'COCO training-image smoke data, not independent accuracy or metric near/far validation.',
          'calibration':sorted(names[:64]),'evaluation':sorted(names[64:]),'sizes':[640,960],
          'source_weights_sha256':digest(DEFAULT_WEIGHTS),'conf':.25,'iou':.5,'seed':42,
          'input':'Exact Eye Torch bilinear resize, BGR->RGB, FP32 /255;1280x720 canvas.',
          'quantization':'Static Conv QDQ, uint8 activations/int8 per-channel weights; non-Conv ops and IO remain FP32.',
          'keep_head_fp32':args.keep_head_fp32,
          'gates':{'max_recall_drop_pp':2.,'max_precision_drop_pp':3.,'min_pi_speedup_vs_torch640':1.5},
          'files':{str(p.relative_to(args.data)):digest(p) for p in paths}}
    for p in paths:
        label=args.data/'labels/train2017'/p.with_suffix('.txt').name
        plan['files'][str(label.relative_to(args.data))]=digest(label) if label.is_file() else None
    args.out.mkdir(parents=True)
    (args.out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    cv2.setNumThreads(1);torch.set_num_threads(4)
    weights=args.out/'yolo26n.pt';shutil.copy2(DEFAULT_WEIGHTS,weights)
    from ultralytics import YOLO
    import onnx
    from onnxruntime.quantization import CalibrationDataReader,QuantFormat,QuantType,quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    fp32=Path(YOLO(weights).export(format='onnx',dynamic=True,simplify=False,opset=17,imgsz=[384,640],device='cpu'))
    prepared=args.out/'yolo26n_prepared.onnx'
    quant_pre_process(str(fp32),str(prepared),skip_symbolic_shape=True)
    graph=onnx.load(str(prepared))
    excluded=[n.name for n in graph.graph.node if n.op_type=='Conv' and n.name.startswith('/model.23/')] if args.keep_head_fp32 else []
    if args.keep_head_fp32 and not excluded:raise ValueError('YOLO26 head names changed; inspect before quantizing')

    class Reader(CalibrationDataReader):
        def __init__(self):self.batches=iter((name,size) for name in plan['calibration'] for size in plan['sizes'])
        def get_next(self):
            item=next(self.batches,None)
            if item is None:return None
            name,size=item;frame,_=image_and_labels(args.data,name)
            return {'images':prepare_image(frame,size).numpy()}

    target=args.out/'yolo26n_int8.onnx'
    quantize_static(str(prepared),str(target),Reader(),quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=['Conv'],activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8,
                    per_channel=True,nodes_to_exclude=excluded,extra_options={'WeightSymmetric':True})
    model=onnx.load(str(target));onnx.checker.check_model(model)
    meta=model.metadata_props.add();meta.key='nimo_precision';meta.value='int8_backbone_fp32_head' if excluded else 'int8_conv_qdq'
    onnx.save(model,str(target))
    counts=Counter(n.op_type for n in model.graph.node)
    if not counts['QuantizeLinear'] or not counts['DequantizeLinear']:raise ValueError('Missing quantization operators')
    manifest={'source_weights_sha256':digest(DEFAULT_WEIGHTS),'operator_counts':dict(counts),'fp32_head_nodes':excluded,
              'artifacts':{p.name:{'sha256':digest(p),'bytes':p.stat().st_size} for p in (fp32,target)},
              'plan_sha256':digest(args.out/'plan.json')}
    (args.out/'export.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':main()
