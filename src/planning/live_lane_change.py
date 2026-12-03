"""把公开 SDK 的车道虚线与车道中心线接入现有换道规划器。"""
import math

from src.driving.geometry import resample_polyline, world_to_vehicle_frame
from src.planning.road_graph import generate_smooth_lane_change


class LiveLaneChange:
    def __init__(self, roads):
        self.lanes = {}
        for road in roads:
            for lane in road.lanes:
                if len(lane.path_points) >= 2:
                    self.lanes[(road.id, lane.id)] = lane
        self.origin = None
        self.destination = None
        self.merging = False
        self.merge_end = None
        self.passed_ids = set()

    def nearest(self, x, y, yaw):
        best_d = float("inf")
        best = None
        for key, lane in self.lanes.items():
            points = lane.path_points
            for a, b in zip(points, points[1:]):
                dx, dy = b.x - a.x, b.y - a.y
                length = math.hypot(dx, dy)
                if length < 0.01 or dx * math.cos(yaw) + dy * math.sin(yaw) < 0.5 * length:
                    continue
                t = max(0, min(1, ((x - a.x) * dx + (y - a.y) * dy) / length**2))
                offset = math.hypot(a.x + t * dx - x, a.y + t * dy - y)
                if offset < best_d:
                    best, best_d = key, offset
        return best

    def adjacent(self, key, left):
        if key not in self.lanes:
            return None
        lane = self.lanes[key]
        border = lane.left_border if left else lane.right_border
        neighbor = lane.left_lane_id if left else lane.right_lane_id
        target = (key[0], neighbor)
        if border.type.name == "DASH_LINE" and target in self.lanes:
            return target
        return None

    @staticmethod
    def traffic(objects, x, y, yaw, offset):
        positions = []
        for obj in objects:
            if obj.type.name not in ("CAR", "TRUCK", "BUS", "STATIC", "ROAD_OBSTACLE"):
                continue
            fwd, lat = world_to_vehicle_frame(x, y, yaw, obj.pos_x, obj.pos_y)
            if abs(lat - offset) < 2.0:
                positions.append(fwd)
        return positions

    def update(self, x, y, yaw, objects, key, request_left, end_xy):
        if key is None or end_xy is None:
            return None
        if self.merging and key == self.destination and world_to_vehicle_frame(x, y, yaw, *self.merge_end)[0] < 0.6:
            self.merging = False
        if self.merging:
            return None
        returning = not request_left and self.origin is not None and key != self.origin
        if not request_left and not returning:
            return None
        target = self.adjacent(key, left=request_left)
        if target is None:
            return None
        lane = self.lanes[target]
        width = (self.lanes[key].width + lane.width) / 2
        shift = width if request_left else -width
        traffic = self.traffic(objects, x, y, yaw, shift)
        if any(-9 < pos < (12 if returning else 17) for pos in traffic):
            return None
        ahead = [pos for pos in self.traffic(objects, x, y, yaw, 0) if pos > 0]
        if returning and any(obj.id in self.passed_ids and
                             world_to_vehicle_frame(x, y, yaw, obj.pos_x, obj.pos_y)[0] > -6
                             for obj in objects):
            return None
        if returning and ahead and min(ahead) < 23:
            return None
        # 目标是原车道或其延伸线时，才允许向右回归。
        goal_fwd, goal_lat = world_to_vehicle_frame(x, y, yaw, *end_xy)
        if returning and (goal_lat > -width * 0.45 or goal_fwd < 4):
            return None
        distance = min(17, max(8, min(ahead, default=24) - 4.8)) if request_left else 15
        transition = generate_smooth_lane_change(x, y, yaw, shift, distance, tail_straight_m=1)
        last = transition[-1]
        pts = lane.path_points
        idx = min(range(len(pts)), key=lambda i: math.hypot(pts[i].x-last.x, pts[i].y-last.y))
        forward = [(p.x,p.y) for p in pts[idx:] if world_to_vehicle_frame(last.x,last.y,yaw,p.x,p.y)[0] > 0.6]
        path = resample_polyline([(w.x,w.y) for w in transition] + forward)
        if request_left and self.origin is None:
            self.origin = key
        if target == self.origin:
            self.origin = None
        if request_left:
            for obj in objects:
                fwd, lat = world_to_vehicle_frame(x, y, yaw, obj.pos_x, obj.pos_y)
                if obj.type.name in ("CAR","TRUCK","BUS") and abs(lat) < 2 and 0 < fwd < 20:
                    self.passed_ids.add(obj.id)
        self.merge_end = (last.x, last.y)
        self.destination = target
        self.merging = True
        return path
