"""Local Unix socket adapter for an existing ROS RGB topic; no motor interface."""
import argparse
import json
from pathlib import Path
import socket
import struct
import threading
import time

import numpy as np


def read_exact(connection,length):
    chunks=bytearray()
    while len(chunks)<length:
        part=connection.recv(length-len(chunks))
        if not part:raise ValueError('Camera bridge disconnected')
        chunks.extend(part)
    return bytes(chunks)


class ImageSocketCapture:
    def __init__(self,path):
        self.socket=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.socket.settimeout(5)
        try:self.socket.connect(str(path))
        except Exception:self.socket.close();raise
        self.metadata=None;self.last_seq=-1

    def read(self):
        self.socket.sendall(b'F')
        length=struct.unpack('!I',read_exact(self.socket,4))[0]
        if not 0<length<=4096:raise ValueError('Invalid camera header size')
        meta=json.loads(read_exact(self.socket,length))
        h,w,step=meta['height'],meta['width'],meta['step']
        if (any(type(v) is not int for v in (h,w,step,meta['seq'])) or not 0<h<=4096 or not 0<w<=4096
                or not w*3<=step<=w*3+4096 or h*step>32*1024*1024 or meta['encoding'] not in ('rgb8','bgr8')
                or meta['seq']<=self.last_seq or not np.isfinite(meta['receipt_monotonic'])):
            raise ValueError('Invalid camera frame metadata')
        raw=read_exact(self.socket,h*step)
        frame=np.frombuffer(raw,np.uint8).reshape(h,step)[:,:w*3].reshape(h,w,3)
        if meta['encoding']=='rgb8':frame=frame[:,:,::-1]
        self.metadata=meta;self.last_seq=meta['seq']
        return True,frame.copy()

    def get(self,key):return 0.  # Live source has no file playback rate.
    def release(self):self.socket.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket',type=Path,required=True)
    parser.add_argument('--topic',default='/ascamera/camera_publisher/rgb0/image')
    args=parser.parse_args()
    import rclpy
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from sensor_msgs.msg import Image
    if args.socket.exists():raise ValueError('Choose a fresh socket path; existing sockets are preserved')
    rclpy.init();node=rclpy.create_node('nimo_eye_camera_reader',enable_rosout=False,start_parameter_services=False)
    condition=threading.Condition();latest=None;seq=0

    def observe(message):
        nonlocal latest,seq
        with condition:
            seq+=1
            latest=(message,seq,time.monotonic());condition.notify_all()

    subscription=node.create_subscription(Image,args.topic,observe,QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
    thread=threading.Thread(target=rclpy.spin,args=(node,),daemon=True);thread.start()
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    try:
        with condition:
            if not condition.wait_for(lambda:latest is not None,timeout=15):
                raise ValueError('No camera image during bounded startup')
        server.bind(str(args.socket));server.settimeout(90);server.listen(1)
        print(json.dumps({'ready':str(args.socket),'topic':args.topic}),flush=True)
        connection,_=server.accept()
        with connection:
            connection.settimeout(10);last=-1
            while connection.recv(1)==b'F':
                with condition:
                    if not condition.wait_for(lambda:latest is not None and latest[1]>last,timeout=3):
                        raise ValueError('No new camera image within3 seconds')
                    message,last,stamp=latest
                meta={'seq':last,'height':message.height,'width':message.width,'step':message.step,
                      'encoding':message.encoding,'receipt_monotonic':stamp,'frame_id':message.header.frame_id,
                      'header_ros_ns':message.header.stamp.sec*1000000000+message.header.stamp.nanosec}
                body=bytes(message.data)
                if len(body)!=message.height*message.step:raise ValueError('Truncated ROS image')
                header=json.dumps(meta).encode()
                connection.sendall(struct.pack('!I',len(header))+header+body)
    except (BrokenPipeError,ConnectionResetError):pass
    finally:
        server.close()
        if args.socket.exists():args.socket.unlink()
        rclpy.shutdown();thread.join(timeout=2);node.destroy_node()


if __name__=='__main__':main()
