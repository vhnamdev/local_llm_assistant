import unittest
import urllib.request

import numpy as np

from .mjpeg import MjpegServer


class MjpegTests(unittest.TestCase):
    def test_streams_latest_frame_on_loopback_only(self):
        server = MjpegServer(0)
        try:
            self.assertEqual(server.server.server_address[0], '127.0.0.1')
            server.publish(np.full((24, 32, 3), 200, np.uint8))
            with urllib.request.urlopen(f'http://127.0.0.1:{server.port}/stream', timeout=3) as reply:
                self.assertIn('multipart/x-mixed-replace', reply.headers['Content-Type'])
                head = reply.read(200)
            self.assertIn(b'Content-Type: image/jpeg', head)
            self.assertIn(b'\xff\xd8', head)  # JPEG start marker
            with urllib.request.urlopen(f'http://127.0.0.1:{server.port}/', timeout=3) as reply:
                self.assertIn(b'/stream', reply.read())
        finally:
            server.close()


if __name__ == '__main__':
    unittest.main()
