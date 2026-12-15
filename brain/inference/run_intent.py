"""Explicit candidate/text/recorded-image preview. Never sends a motor or servo request."""
import argparse
import json
from pathlib import Path
import torch

from data.intent_vnext import CONTRACT
from inference.intent import IntentPlanner
from inference.command_input import compact_command
from inference.intent_routing import execution_check


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--text',required=True)
    p.add_argument('--router',type=Path,help='Matched routing policy, or frozen Decision checkpoint for a tagged SLM')
    p.add_argument('--image',type=Path,help='Optional recorded image; no live camera ownership or motion')
    a=p.parse_args();torch.set_num_threads(1)
    planner=IntentPlanner(a.checkpoint,router_checkpoint=a.router);action=planner.predict(a.text,False)
    result={'schema':planner.contract,'text':a.text,'action':action,'route':planner.last_route,'motion_allowed':False,'production_model_changed':False}
    if planner.last_input is not None:result['language_input']=planner.last_input
    result['execution']=execution_check(compact_command(a.text),action)
    if a.image:
        import cv2
        from eye.detector import YoloDetector,DEFAULT_RUNTIME_WEIGHTS
        from eye.colour import observations,preview_target
        frame=cv2.imread(str(a.image))
        if frame is None:p.error('Cannot read recorded image')
        detector=YoloDetector(DEFAULT_RUNTIME_WEIGHTS,threads=1)
        detections=observations(frame,detector.detect(frame,640),detector.names)
        result['preview']=preview_target(action,detections)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
