"""Recorded-image colour/target preview. Pixel boxes never become metric motion goals."""
import cv2
import numpy as np

from data.intent_vnext import SCHEMA
from data.generators.generate_nimo_v2 import ARM_SKILLS


def colour(frame,box):
    x0,y0,x1,y1=map(int,box);w=x1-x0;h=y1-y0
    # shortcut: centre-box colour can include background, require foreground masks and camera colour validation before physical targeting.
    crop=frame[y0+int(h*.2):y1-int(h*.2),x0+int(w*.2):x1-int(w*.2)]
    if crop.shape[0]*crop.shape[1]<16:return 'unknown',0.
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV);hue,saturation,value=np.moveaxis(hsv,-1,0)
    chromatic=(saturation>=80)&(value>=50)
    masks={'black':value<50,'white':(saturation<40)&(value>=200),
           'red':chromatic&((hue<10)|(hue>=170)), 'orange':chromatic&(hue>=10)&(hue<25),
           'yellow':chromatic&(hue>=25)&(hue<35),'green':chromatic&(hue>=35)&(hue<85),
           'blue':chromatic&(hue>=90)&(hue<135),'purple':chromatic&(hue>=135)&(hue<170)}
    name,fraction=max(((name,float(mask.mean())) for name,mask in masks.items()),key=lambda item:item[1])
    return (name,fraction) if fraction>=.6 else ('unknown',fraction)


def observations(frame,boxes,names):
    if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3 or min(frame.shape[:2])<1:
        raise ValueError('Expected nonempty BGR uint8 image')
    boxes=np.asarray(boxes,dtype=float)
    if boxes.ndim!=2 or boxes.shape[1]!=6 or not np.isfinite(boxes).all():raise ValueError('Expected finite detector boxes Nx6')
    h,w=frame.shape[:2];result=[]
    for i,(x0,y0,x1,y1,score,cls) in enumerate(boxes):
        if not 0<=score<=1 or int(cls)!=cls or int(cls) not in names:raise ValueError('Invalid detector class/confidence')
        if x1<=x0 or y1<=y0:raise ValueError('Reversed detector box')
        box=[max(0,min(w,round(x0))),max(0,min(h,round(y0))),max(0,min(w,round(x1))),max(0,min(h,round(y1)))]
        if score<.25 or box[2]<=box[0] or box[3]<=box[1]:continue
        name,fraction=colour(frame,box);label=names[int(cls)]
        if label=='sports ball':label='ball'
        center=(box[0]+box[2])/(2*w)
        result.append({'id':i,'class_id':int(cls),'class_name':names[int(cls)],'source_box_pixels':[float(v) for v in (x0,y0,x1,y1)],
                       'object':label,'color':name,'color_fraction':fraction,'confidence':float(score),
                       'box_pixels':box,'position':'left' if center<1/3 else 'right' if center>2/3 else 'center'})
    return result


def preview_target(action,detections):
    result={'scope':'recorded_image_preview','motion_allowed':False,'metric_target':None,'capture_freshness_verified':False}
    if not isinstance(action,dict) or set(action)!={'skill','args'} or action['skill'] not in SCHEMA or not isinstance(action['args'],dict):
        raise ValueError('Invalid intent')
    skill=action['skill'];args=action['args'];fields=SCHEMA[skill]
    if set(args)!=set(fields) or any(type(args[k]) is not type(v[0]) or args[k] not in v for k,v in fields.items()):raise ValueError('Invalid intent arguments')
    if skill in ARM_SKILLS:return {**result,'status':'blocked_unavailable','hardware_arm_available':False}
    if skill=='no_action':return {**result,'status':'clarify' if args['reason']=='ambiguous' else 'no_action','reason':args['reason']}
    if skill not in ('approach_object','query_visible'):return {**result,'status':'intent_preview_only'}
    candidates=[d for d in detections if (args['object']=='any' or d['object']==args['object'])
                and (args['color']=='any' or d['color']==args['color'])]
    position=args['position']
    if position in ('nearest','farthest'):return {**result,'status':'needs_metric_range','candidates':candidates}
    if position!='any':candidates=[d for d in candidates if d['position']==position]
    if skill=='query_visible':return {**result,'status':'visibility_preview','found':bool(candidates),'candidates':candidates}
    if args['object']==args['color']==position=='any':return {**result,'status':'clarify','reason':'missing_target'}
    if not candidates:return {**result,'status':'not_visible'}
    if len(candidates)>1:return {**result,'status':'clarify','reason':'multiple_matching_objects','candidates':candidates}
    return {**result,'status':'target_selected_preview','target':candidates[0]}
