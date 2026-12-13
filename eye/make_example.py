"""Create the reproducible12s synthetic camera pan from the bundled public training-image example."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():parser.error('Choose a fresh output path')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    raw=cv2.imread(str(Path(__file__).parent/'examples/street.jpg'))
    if raw is None:raise ValueError('Bundled example image missing')
    h,w=raw.shape[:2];scale=min(1280/w,720/h);nw,nh=round(w*scale),round(h*scale)
    image=np.full((720,1280,3),114,np.uint8);x,y=(1280-nw)//2,(720-nh)//2
    image[y:y+nh,x:x+nw]=cv2.resize(raw,(nw,nh))
    writer=cv2.VideoWriter(str(args.out),cv2.VideoWriter_fourcc(*'mp4v'),30,(1280,720))
    if not writer.isOpened():raise ValueError('Video writer unavailable')
    try:
        for i in range(360):
            t=i/30;matrix=np.float32([[1,0,25*np.sin(t*2*np.pi/6)],[0,1,8*np.sin(t*2*np.pi/4)]])
            writer.write(cv2.warpAffine(image,matrix,(1280,720),borderValue=(114,114,114)))
    finally:writer.release()
    capture=cv2.VideoCapture(str(args.out));ok,_=capture.read();frames=capture.get(cv2.CAP_PROP_FRAME_COUNT);capture.release()
    assert ok and frames==360,'Generated video is incomplete'
    print(f'{args.out}:360 synthetic frames,12s; not real camera evidence')


if __name__=='__main__':main()
