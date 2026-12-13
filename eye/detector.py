"""Native NIMO YOLO26 adapter: exactly one rectangular full-frame forward pass."""
from pathlib import Path
import ast
import math

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms,nms

DEFAULT_WEIGHTS=Path(__file__).parent/'models/yolo26n.pt'
DEFAULT_RUNTIME_WEIGHTS=Path(__file__).parent/'models/yolo26n_int8.onnx'


def input_shape(width,height,size,stride=32):
    scale=size/max(width,height)
    return (min(math.ceil(height*scale/stride)*stride,size),min(math.ceil(width*scale/stride)*stride,size))


def prepare_image(frame,size,device='cpu'):
    height,width=frame.shape[:2];shape=input_shape(width,height,size)
    tensor=torch.from_numpy(np.ascontiguousarray(frame)).to(device).permute(2,0,1)[None].flip(1).float().div_(255)
    return F.interpolate(tensor,size=shape,mode='bilinear',align_corners=False)


class YoloDetector:
    def __init__(self,weights=DEFAULT_WEIGHTS,*,device='cpu',conf=.25,threads=4):
        weights=Path(weights)
        if not weights.is_file():raise ValueError(f'Eye weights missing: {weights}')
        if not math.isfinite(conf) or not 0<=conf<=1:raise ValueError('Invalid detector confidence')
        if type(threads) is not int or not 1<=threads<=8:raise ValueError('Threads must be1..8')
        self.device=str(device);self.conf=conf;self.weights=weights
        self.session=None
        self.backend='pytorch';self.precision='fp32'
        if weights.suffix=='.onnx':
            if self.device!='cpu':raise ValueError('ONNX Eye currently requires CPU')
            import onnxruntime as ort
            options=ort.SessionOptions();options.intra_op_num_threads=threads;options.inter_op_num_threads=1
            options.add_session_config_entry('session.intra_op.allow_spinning','0')
            options.add_session_config_entry('session.inter_op.allow_spinning','0')
            self.session=ort.InferenceSession(str(weights),sess_options=options,providers=['CPUExecutionProvider'])
            inputs=self.session.get_inputs()
            if len(inputs)!=1 or inputs[0].type!='tensor(float)' or len(inputs[0].shape)!=4:
                raise ValueError('Expected one float32 NCHW ONNX input')
            metadata=self.session.get_modelmeta().custom_metadata_map
            self.fixed_size=int(metadata.get('nimo_fixed_size','0'))
            if self.fixed_size and not 32<=self.fixed_size<=1920:raise ValueError('Invalid fixed detector size')
            self.names=ast.literal_eval(metadata.get('names','{}'))
            if not isinstance(self.names,dict) or not self.names or any(type(k) is not int or k<0 or not isinstance(v,str) for k,v in self.names.items()):
                raise ValueError('Invalid ONNX class metadata')
            self.input_name=inputs[0].name
            self.backend='onnxruntime';self.precision=metadata.get('nimo_precision','fp32')
        else:
            from ultralytics import YOLO
            self.model=YOLO(str(weights)).model.to(self.device).eval()
            self.names=dict(self.model.names);self.model.fuse()
            self.model.model[-1].max_det=300
        self.network_calls=0

    @torch.inference_mode()
    def detect(self,frame,size=640):
        if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3 or min(frame.shape[:2])<1:
            raise ValueError('Eye expects a nonempty BGR uint8 image')
        if type(size) is not int or not 32<=size<=1920:raise ValueError('Invalid input size')
        height,width=frame.shape[:2];shape=input_shape(width,height,size)
        if self.session is not None and self.fixed_size:
            shape=(self.fixed_size,self.fixed_size)
            tensor=torch.from_numpy(np.ascontiguousarray(frame)).permute(2,0,1)[None].flip(1).float().div_(255)
            tensor=F.interpolate(tensor,size=shape,mode='bilinear',align_corners=False)
        else:tensor=prepare_image(frame,size,self.device)
        if self.session is None:out=self.model(tensor)[0].float()
        else:out=torch.from_numpy(self.session.run(None,{self.input_name:tensor.numpy()})[0])
        self.network_calls+=1
        if out.ndim!=3 or out.shape[0]!=1 or out.shape[2]!=6 or not torch.isfinite(out).all():
            raise ValueError('Expected finite end-to-end YOLO output [1,N,6]')
        boxes=out[0];boxes=boxes[boxes[:,4]>=.05].clone()
        boxes[:,[0,2]]*=width/shape[1];boxes[:,[1,3]]*=height/shape[0]
        if len(boxes):boxes=boxes[batched_nms(boxes[:,:4],boxes[:,4],boxes[:,5].long(),.55)]
        result=boxes[boxes[:,4]>=self.conf].cpu().numpy()
        if len(result)>1:
            keep=nms(torch.as_tensor(result[:,:4]),torch.as_tensor(result[:,4]),.7).numpy()
            result=result[np.sort(keep)]
        return result
