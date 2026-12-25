"""Measure the base-frame position of one coloured target (or the left/right one) using aligned RGB-D."""
import json
import time

import cv2
import numpy as np


# Same hue bands as eye/colour.py (OpenCV hue 0..179); white/black are not distinct enough to drive to.
HUES = {'red': [(0, 10), (170, 180)], 'orange': [(10, 25)], 'yellow': [(25, 35)], 'green': [(35, 85)],
        'blue': [(90, 135)], 'purple': [(135, 170)]}


def colour_mask(rgb, color):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    return np.bitwise_or.reduce([cv2.inRange(hsv, (lo, 80, 50), (hi - 1, 255, 255)) for lo, hi in HUES[color]])


def locate(rgb, depth_mm, intrinsics, rotation, translation, pick=None, near=None, color='blue'):
    if rgb.shape[:2] != depth_mm.shape:
        raise ValueError('RGB and depth sizes differ')
    fx, fy, cx, cy = intrinsics
    if not np.isfinite(intrinsics).all() or min(fx, fy) <= 0:
        raise ValueError('Invalid camera intrinsics')
    if color not in HUES:
        raise ValueError(f'Cannot locate a {color} target (supported: {", ".join(HUES)})')
    mask = colour_mask(rgb, color)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    def measurable(i):
        z = depth_mm[labels == i]
        return ((z >= 250) & (z <= 3000)).mean() >= .6
    # A coloured region without usable depth (far background, reflections) cannot be the approach target.
    regions = [i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] >= 500 and measurable(i)]
    if not regions:
        raise ValueError(f'Expected one {color} region; found 0')
    if near is not None:
        # Later approach passes follow the target chosen first: nearest region to where it should now be.
        measured = []
        for i in regions:
            try:
                measured.append(measure(i, labels, stats, rgb, depth_mm, fx, fy, cx, cy, rotation, translation))
            except ValueError:
                pass
        away = lambda m: np.hypot(m['base_forward_m']-near[0], m['base_lateral_m']-near[1])
        measured = [m for m in measured if away(m) <= .4]  # farther off it is another thing of the same colour
        if not measured:
            raise ValueError(f'Chosen {color} target is no longer measurable')
        return min(measured, key=away)
    if pick in ('left', 'right'):
        centre = lambda i: stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2
        regions = [(min if pick == 'left' else max)(regions, key=centre)]  # image left is robot left
    if pick == 'nearest' and len(regions) > 1:  # only a clear winner: a similar distance still has to be asked about
        far = lambda i: float(np.median(depth_mm[(labels == i) & (depth_mm >= 250) & (depth_mm <= 3000)]))
        regions.sort(key=far)
        if far(regions[1]) >= 1.5 * far(regions[0]):
            regions = regions[:1]
    if len(regions) != 1:
        raise ValueError(f'Expected one {color} region; found {len(regions)} (say left or right)')
    return measure(regions[0], labels, stats, rgb, depth_mm, fx, fy, cx, cy, rotation, translation)


def measure(idx, labels, stats, rgb, depth_mm, fx, fy, cx, cy, rotation, translation):
    x, y, w, h, area = map(int, stats[idx])
    if x == 0 or y == 0 or x+w >= rgb.shape[1] or y+h >= rgb.shape[0]:
        raise ValueError('Target region is clipped at frame edge')
    # Ignore depth interpolation close to colour boundaries.
    mask = cv2.erode(np.uint8(labels == idx), np.ones((7, 7), dtype=np.uint8)).astype(bool)
    rows, cols = np.where(mask)
    z = depth_mm[mask].astype(float) / 1000
    valid = (z >= .25) & (z <= 3.)
    if not len(z) or valid.mean() < .6:
        raise ValueError('Insufficient valid depth on the target region')
    z, rows, cols = z[valid], rows[valid], cols[valid]
    if np.ptp(np.quantile(z, [.1, .9])) > .15:
        raise ValueError('Target region spans inconsistent ranges')
    optical = np.array([(cols-cx)*z/fx, (rows-cy)*z/fy, z])
    base = rotation @ optical + np.asarray(translation)[:, None]
    return {'box_xywh':[x,y,w,h], 'pixels':area, 'valid_depth_fraction':float(valid.mean()),
            'depth_m':float(np.median(z)),
            'base_forward_m':float(np.quantile(base[0], .1)),
            'base_lateral_m':float(np.median(base[1]))}


def quaternion_matrix(q):
    q = np.asarray(q, dtype=float)
    if abs(np.linalg.norm(q)-1) > .01:
        raise ValueError('Invalid optical-to-base transform')
    v = q[:3]
    cross = np.cross(v, np.eye(3)).T
    return np.eye(3) + 2 * (q[3]*cross + cross @ cross)


def sample(pick=None, near=None, color='blue'):
    import rclpy
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = rclpy.create_node('nimo_mission_depth')
    tf = Buffer()
    listener = TransformListener(tf, node)
    samples = {k:{} for k in ('rgb','depth','info')}
    def receive(key, msg):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        cache = samples[key]
        cache[stamp] = msg
        if len(cache)>6:
            del cache[min(cache)]
    prefix = '/ascamera/camera_publisher/'
    subscriptions = [node.create_subscription(typ, prefix+topic, lambda m,k=key: receive(k,m),
                     qos_profile_sensor_data) for key,topic,typ in
                     [('rgb','rgb0/image',Image),('depth','depth0/image_raw',Image),
                      ('info','rgb0/camera_info',CameraInfo)]]
    end = time.monotonic()+8
    failure = 'No fresh synchronized registered RGB-D sample and transform'
    try:
        while time.monotonic()<end:
            rclpy.spin_once(node, timeout_sec=.1)
            stamps = set.intersection(*(set(v) for v in samples.values()))
            if not stamps:
                continue
            stamp = max(stamps)
            now = node.get_clock().now().nanoseconds
            if not 0 <= now-stamp <= 250_000_000:
                continue
            rgb, dep, info = [samples[k].pop(stamp) for k in ('rgb','depth','info')]
            if (not rgb.header.frame_id or len({m.header.frame_id for m in (rgb,dep,info)}) != 1
                  or (rgb.width,rgb.height)!=(dep.width,dep.height)
                  or (rgb.width,rgb.height)!=(info.width,info.height)
                  or rgb.encoding!='bgr8' or dep.encoding!='16UC1'
                  or rgb.step!=rgb.width*3 or dep.step!=dep.width*2 or dep.is_bigendian
                  or any(abs(v)>1e-8 for v in info.d)):
                raise ValueError('RGB/depth registration or encoding contract failed')
            frame = np.frombuffer(rgb.data,np.uint8).reshape(rgb.height,rgb.width,3)
            depth = np.frombuffer(dep.data,'<u2').reshape(dep.height,dep.width)
            try:
                t = tf.lookup_transform('base_footprint',rgb.header.frame_id,Time()).transform
                q = t.rotation
                result = locate(frame,depth,(info.k[0],info.k[4],info.k[2],info.k[5]),
                                quaternion_matrix([q.x,q.y,q.z,q.w]),[t.translation.x,t.translation.y,t.translation.z],
                                pick=pick, near=near, color=color)
                result['capture_age_s'] = (node.get_clock().now().nanoseconds-stamp)/1e9
                if result['capture_age_s']>.25:
                    raise ValueError('RGB-D result exceeded freshness deadline')
                return result
            except Exception as exc:
                failure = str(exc)
        raise ValueError(failure)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    try:
        import sys
        print(json.dumps({'target':sample(**json.loads(sys.argv[1] if len(sys.argv) > 1 else '{}'))},allow_nan=False))
    except ValueError as error:
        print(json.dumps({'error':str(error)}))
