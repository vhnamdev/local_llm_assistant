"""Run NIMO Eye on a camera/video. No sibling-project, ROS, motor or cloud dependency."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from . import Eye,Schedule
from .detector import DEFAULT_RUNTIME_WEIGHTS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='0')
    parser.add_argument('--weights',type=Path,default=DEFAULT_RUNTIME_WEIGHTS)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=1,help='CPU threads; default1 leaves CPU for Ear and sensors')
    parser.add_argument('--low',type=int,default=640);parser.add_argument('--high',type=int,default=960)
    parser.add_argument('--high-interval',type=float,default=1.)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--save-video',type=Path)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--serve-mjpeg',type=int,metavar='PORT',help='Serve annotated frames on 127.0.0.1:PORT (view via SSH tunnel)')
    parser.add_argument('--duration',type=float,help='Stop a live capture after this many seconds (1..300)')
    args=parser.parse_args()
    if not 1<=args.threads<=8:parser.error('Threads must be1..8')
    if args.duration is not None and (not math.isfinite(args.duration) or not 1<=args.duration<=300):parser.error('Duration must be1..300 seconds')
    for path in (args.report,args.save_video):
        if path is not None and path.exists():parser.error(f'Preserve previous output: {path}')
        if path is not None:path.parent.mkdir(parents=True,exist_ok=True)
    if not args.weights.is_file():parser.error('Weights missing')
    config=Schedule(args.low,args.high,args.high_interval)
    root=Path(__file__).parent
    provenance={'weights_sha256':hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in root.glob('*.py') if not p.name.startswith('test_')}}
    cv2.setNumThreads(1);torch.set_num_threads(args.threads)
    source=int(args.source) if args.source.isdigit() else args.source
    ros_source=isinstance(source,str) and source.startswith('ros:')
    if ros_source:
        from .ros_camera import ImageSocketCapture
        cap=ImageSocketCapture(source[4:])
    else:cap=cv2.VideoCapture(source)
    writer=None;eye=None;stream=None
    records=[];presented=[];frames=0;latest=None;started=None
    try:
        ok,frame=cap.read()
        if not ok:raise ValueError('Cannot read camera/video')
        eye=Eye(weights=args.weights,device=args.device,schedule=config,threads=args.threads);eye.warmup(frame)
        if ros_source:ok,frame=cap.read()  # Refresh after startup model warmup.
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not 1<=fps<=120:fps=30.
        if args.save_video:
            writer=cv2.VideoWriter(str(args.save_video),cv2.VideoWriter_fourcc(*'mp4v'),fps,(frame.shape[1],frame.shape[0]))
            if not writer.isOpened():raise ValueError('Video writer unavailable')
        if args.serve_mjpeg:
            from .mjpeg import MjpegServer
            stream=MjpegServer(args.serve_mjpeg);print(f'Eye live view on 127.0.0.1:{stream.port}',flush=True)
        started=time.monotonic();deadline=started
        while ok:
            stamp=cap.metadata['receipt_monotonic'] if ros_source else time.monotonic()
            eye.submit(frame,stamp);view=eye.view(frame,time.monotonic())
            for result in view['passes']:latest=result;presented.append(result)
            canvas=frame.copy();boxes=view['display_tracks']
            for box in boxes:
                x0,y0,x1,y1=np.round(box['box']).astype(int)
                color=(30,170,255) if box['estimated'] else (70,220,90)
                cv2.rectangle(canvas,(x0,y0),(x1,y1),color,2)
                text=f"{eye.detector.names[box['class_id']]} #{box['id']} age={box['age_s']:.2f}s"
                if box['estimated']:text+=' EST'
                cv2.putText(canvas,text,(max(0,x0),max(16,y0-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
            frames+=1;elapsed=time.monotonic()-started
            cv2.putText(canvas,f'NIMO Eye | display {frames/max(elapsed,.001):.1f}fps | detect {eye.worker.calls/max(elapsed,.001):.1f}Hz',
                        (12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
            if latest:cv2.putText(canvas,f"Last {latest['kind']} {latest['size']}px {latest['inference_ms']:.1f}ms",(12,49),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
            records.append({'frame':frames,'elapsed_s':elapsed,'display_boxes':len(boxes),'passes_received':len(view['passes']),
                            'max_observation_age_s':max((b['age_s'] for b in boxes),default=0.),
                            'camera':dict(cap.metadata) if ros_source else None,
                            'bridge_receipt_age_s':time.monotonic()-stamp if ros_source else None})
            if writer is not None:writer.write(canvas)
            if stream is not None:stream.publish(canvas)
            if not args.headless:
                cv2.imshow('NIMO Eye | orange=display estimates | Q to quit',canvas)
                if cv2.waitKey(1)&255 in (ord('q'),27):break
            if args.duration is not None and time.monotonic()-started>=args.duration:break
            if not isinstance(source,int) and not ros_source:deadline+=1/fps;time.sleep(max(0.,deadline-time.monotonic()))
            ok,frame=cap.read()
    finally:
        if stream is not None:stream.close()
        if eye is not None:eye.close()
        cap.release()
        if writer is not None:writer.release()
        if not args.headless:cv2.destroyAllWindows()
    elapsed=time.monotonic()-started
    assert eye.detector.network_calls==eye.worker.calls+2,'Unexpected second inference at runtime'
    report={'module':'nimo.eye','configuration':config.__dict__,'weights':str(args.weights),'device':args.device,'provenance':provenance,
            'backend':eye.detector.backend,'precision':eye.detector.precision,'threads':args.threads,
            'source':str(source),'live_ros_camera':ros_source,
            'frames':frames,'inference_calls':eye.worker.calls,'warmup_calls':2,'network_calls':eye.detector.network_calls,
            'dropped_input_frames':eye.worker.dropped,'elapsed_s':elapsed,'display_fps':frames/elapsed,
            'detector_hz':eye.worker.calls/elapsed,'records':records,'presented_passes':presented,
            'scope':'Local Eye module; predicted display tracks are not navigation observations. No range/accuracy/target-hardware claim.'}
    args.report.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('records','presented_passes')},indent=2))


if __name__=='__main__':main()
