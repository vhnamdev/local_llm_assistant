"""NIMO Eye public API. Actual measurements and display predictions are separate channels."""
import time

from .near_first import Schedule,LatestFrameWorker,DisplayTracks


class Eye:
    def __init__(self,*,weights=None,device='cpu',schedule=Schedule(),detector=None,threads=4,high_allowed=None):
        if detector is None:
            from .detector import YoloDetector,DEFAULT_WEIGHTS
            detector=YoloDetector(DEFAULT_WEIGHTS if weights is None else weights,device=device,threads=threads)
        if getattr(detector,'fixed_size',0):
            raise ValueError('Fixed-size candidate is benchmark-only; Eye requires two actual inference resolutions')
        self.detector=detector;self.schedule=schedule;self.display=DisplayTracks()
        self.worker=LatestFrameWorker(self.detector.detect,schedule,high_allowed=high_allowed)
        self.started=False

    def warmup(self,frame):
        """Startup only; call before submit. Runtime does not add a crop/second pass."""
        if self.started:raise ValueError('Warm up before submitting frames')
        for size in (self.schedule.low,self.schedule.high):self.detector.detect(frame,size)

    def submit(self,frame,stamp=None):
        self.started=True
        self.worker.submit(frame,time.monotonic() if stamp is None else stamp)

    def measurements(self,stamp=None):
        """Drain actual detector results without waiting for camera/display work."""
        stamp=time.monotonic() if stamp is None else stamp
        return [self._measurement(result,stamp) for result in self.worker.take()]

    @staticmethod
    def _measurement(result,stamp):
        return {**{k:result[k] for k in ('stamp','size','kind','inference_ms')},
                'boxes':result['boxes'].copy(),'age_s':stamp-result['stamp'],
                'estimated':False,'coordinates_frame':'source_image','image_shape':list(result['frame'].shape[:2])}

    def view(self,frame,stamp=None):
        stamp=time.monotonic() if stamp is None else stamp
        observations=[];passes=[]
        for result in self.worker.take():
            self.display.observe(result['boxes'],result['frame'],result['stamp'],high=result['kind']=='high',
                                 display_frame=frame,display_stamp=stamp)
            metadata={k:result[k] for k in ('stamp','size','kind','inference_ms')}
            passes.append(metadata)
            observations.append(self._measurement(result,stamp))
        return {'observations':observations,'display_tracks':self.display.advance(frame,stamp),'passes':passes,
                'inference_calls':self.worker.calls,'dropped_input_frames':self.worker.dropped}

    def close(self):self.worker.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
