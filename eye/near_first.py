"""One pass per selected frame, periodic high resolution and age-labelled display-only flow tracks."""
from dataclasses import dataclass
import math
import threading
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class Schedule:
    low: int = 640
    high: int = 960
    high_interval: float = 1.

    def __post_init__(self):
        if type(self.low) is not int or type(self.high) is not int or not 32<=self.low<self.high<=1920:
            raise ValueError('Expected32..1920 input sizes with low < high')
        if not math.isfinite(self.high_interval) or self.high_interval<=0:raise ValueError('Invalid high-pass interval')


class ResolutionScheduler:
    def __init__(self,config=Schedule()):
        self.config=config;self.last_high=None;self.last_stamp=None

    def choose(self,stamp,*,allow_high=True):
        if type(allow_high) is not bool:raise ValueError('Expected boolean high-pass permission')
        if not math.isfinite(stamp) or (self.last_stamp is not None and stamp<self.last_stamp):raise ValueError('Invalid/reversed frame time')
        self.last_stamp=stamp
        if self.last_high is None:self.last_high=stamp
        if allow_high and stamp-self.last_high>=self.config.high_interval:
            self.last_high=stamp
            return self.config.high,'high'
        return self.config.low,'low'


class LatestFrameWorker:
    """One overwrite input slot; one result per resolution so a fast low pass cannot erase a high pass."""
    def __init__(self,infer,config=Schedule(),*,high_allowed=None):
        if high_allowed is not None and not callable(high_allowed):raise ValueError('Expected a high-pass permission callback')
        self.high_allowed=high_allowed
        self.infer=infer;self.scheduler=ResolutionScheduler(config)
        self.condition=threading.Condition();self.pending=None;self.results={};self.error=None
        self.closed=False;self.calls=0;self.dropped=0
        self.thread=threading.Thread(target=self._run,daemon=True);self.thread.start()

    def submit(self,frame,stamp):
        with self.condition:
            if self.closed:raise ValueError('Worker closed')
            if self.pending is not None:self.dropped+=1
            self.pending=(frame.copy(),float(stamp));self.condition.notify()

    def take(self):
        with self.condition:
            if self.error is not None:raise RuntimeError(f'Inference worker failed: {self.error}')
            results=sorted(self.results.values(),key=lambda r:r['stamp']);self.results={}
            return results

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda:self.closed or self.pending is not None)
                    if self.closed:return
                    frame,stamp=self.pending;self.pending=None
                allow_high=True if self.high_allowed is None else self.high_allowed()
                size,kind=self.scheduler.choose(stamp,allow_high=allow_high);started=time.perf_counter()
                boxes=self.infer(frame,size)
                result={'frame':frame,'stamp':stamp,'boxes':boxes,'size':size,'kind':kind,
                        'inference_ms':(time.perf_counter()-started)*1000}
                with self.condition:
                    self.calls+=1;self.results[kind]=result;self.condition.notify_all()
        except Exception as error:
            with self.condition:self.error=error

    def close(self):
        with self.condition:self.closed=True;self.pending=None;self.condition.notify()
        self.thread.join(timeout=2)


class DisplayTracks:
    """Image-size proxy, NOT range. Held boxes are estimated and never navigation observations."""
    def __init__(self,small_area=.0025,large_ttl=.25,small_ttl=1.2):
        if not 0<small_area<1 or not 0<large_ttl<=small_ttl:raise ValueError('Invalid display expiry')
        self.small_area=small_area;self.large_ttl=large_ttl;self.small_ttl=small_ttl
        self.tracks=[];self.gray=None;self.stamp=None;self.next_id=1

    def _gray(self,frame):return cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    def advance(self,frame,stamp):
        if not math.isfinite(stamp) or (self.stamp is not None and stamp<self.stamp):raise ValueError('Reversed display time')
        gray=self._gray(frame)
        self.tracks=[t for t in self.tracks if stamp-t['observed_at']<=t['ttl']]
        if self.gray is not None and self.gray.shape==gray.shape and stamp!=self.stamp and self.tracks:
            points=[]
            for t in self.tracks:
                x0,y0,x1,y1=t['box']
                points.extend((x,y) for y in np.linspace(y0+(y1-y0)*.2,y1-(y1-y0)*.2,3)
                              for x in np.linspace(x0+(x1-x0)*.2,x1-(x1-x0)*.2,3))
            before=np.asarray(points,np.float32).reshape(-1,1,2)
            after,status,_=cv2.calcOpticalFlowPyrLK(self.gray,gray,before,None,maxLevel=2)
            kept=[]
            if after is not None:
                back,back_status,_=cv2.calcOpticalFlowPyrLK(gray,self.gray,after,None,maxLevel=2)
                for i,t in enumerate(self.tracks):
                    if back is None:break
                    sl=slice(i*9,(i+1)*9)
                    valid=(status[sl,0]>0)&(back_status[sl,0]>0)&(np.linalg.norm(back[sl,0]-before[sl,0],axis=1)<1.5)
                    if valid.sum()<3:continue
                    shift=np.median(after[sl,0][valid]-before[sl,0][valid],axis=0)
                    t['box']=t['box']+np.tile(shift,2);t['estimated']=True
                    kept.append(t)
            self.tracks=kept
        elif self.gray is not None and self.gray.shape!=gray.shape:self.tracks=[]
        self.gray=gray;self.stamp=stamp
        return self.visible(stamp)

    def observe(self,boxes,frame,stamp,*,high=False,display_frame=None,display_stamp=None):
        """Merge actual measurements at their source timestamp, then flow to the display frame."""
        boxes=np.asarray(boxes,dtype=float).reshape(-1,6)
        if not np.isfinite(boxes).all():raise ValueError('Invalid detector output')
        target=frame if display_frame is None else display_frame
        target_stamp=stamp if display_stamp is None else display_stamp
        if target_stamp<stamp:raise ValueError('Display precedes detector source')
        self.advance(target,target_stamp)
        if target_stamp>stamp:
            probe=DisplayTracks(self.small_area,self.large_ttl,self.small_ttl)
            probe.observe(boxes,frame,stamp,high=high)
            aligned=probe.advance(target,target_stamp)
            boxes=np.asarray([np.r_[t['box'],t['score'],t['class_id']] for t in aligned],dtype=float).reshape(-1,6)
        h,w=target.shape[:2];matched=set()
        for row in sorted(boxes,key=lambda r:-r[4]):
            box=row[:4].copy()
            if box[2]<=box[0] or box[3]<=box[1]:continue
            best=None;score=.3
            for t in self.tracks:
                if t['id'] in matched or t['class_id']!=int(row[5]):continue
                a=t['box'];lo=np.maximum(a[:2],box[:2]);hi=np.minimum(a[2:],box[2:])
                inter=np.maximum(hi-lo,0).prod();union=np.prod(a[2:]-a[:2])+np.prod(box[2:]-box[:2])-inter
                iou=inter/union if union>0 else 0
                if iou>score:best=t;score=iou
            if best is None:
                best={'id':self.next_id};self.next_id+=1;self.tracks.append(best)
            small=np.prod(box[2:]-box[:2])/(h*w)<self.small_area
            best.update(box=box,score=float(row[4]),class_id=int(row[5]),observed_at=stamp,estimated=target_stamp>stamp,
                        ttl=self.small_ttl if small and high else self.large_ttl,small_proxy=bool(small))
            matched.add(best['id'])

    def visible(self,stamp):
        return [{**t,'box':t['box'].copy(),'age_s':max(0.,stamp-t['observed_at'])}
                for t in self.tracks if 0<=stamp-t['observed_at']<=t['ttl']]
