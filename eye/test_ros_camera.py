import json
import socket
import struct
import threading
import time
import unittest

import numpy as np

from .ros_camera import ImageSocketCapture,read_exact


class CameraWireTests(unittest.TestCase):
    def capture(self,meta,payload=b''):
        client,server=socket.socketpair();client.settimeout(1);server.settimeout(1)
        capture=ImageSocketCapture.__new__(ImageSocketCapture)
        capture.socket=client;capture.metadata=None;capture.last_seq=-1
        def send():
            try:
                self.assertEqual(server.recv(1),b'F')
                header=json.dumps(meta).encode();wire=struct.pack('!I',len(header))+header+payload
                for start in range(0,len(wire),7):server.sendall(wire[start:start+7])
            finally:server.close()
        thread=threading.Thread(target=send);thread.start()
        return capture,thread

    def test_rgb_padding_and_source_timestamp_are_preserved(self):
        stamp=time.monotonic()
        meta={'height':1,'width':2,'step':8,'seq':3,'encoding':'rgb8','receipt_monotonic':stamp}
        capture,thread=self.capture(meta,bytes([255,0,0,0,255,0,99,99]))
        try:
            ok,frame=capture.read()
            self.assertTrue(ok);np.testing.assert_array_equal(frame,[[[0,0,255],[0,255,0]]])
            self.assertEqual(capture.metadata['receipt_monotonic'],stamp)
            self.assertTrue(frame.flags.writeable)
        finally:capture.release();thread.join(1)

    def test_bad_dimensions_and_truncated_payload_are_rejected(self):
        base={'height':1,'width':1,'step':3,'seq':1,'encoding':'bgr8','receipt_monotonic':time.monotonic()}
        for meta in ({**base,'width':10000},base):
            capture,thread=self.capture(meta,b'')
            try:
                with self.assertRaises(ValueError):capture.read()
            finally:capture.release();thread.join(1)


if __name__=='__main__':unittest.main()
