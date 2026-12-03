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
        self.original_blocker = None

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

    def lane_pose(self, key, x, y, yaw):
        if key not in self.lanes:
            return x, y, yaw
        best = None
        points = self.lanes[key].path_points
        for a,b in zip(points,points[1:]):
            dx,dy=b.x-a.x,b.y-a.y
            length=dx*dx+dy*dy
            if length<0.001:
                continue
            t=max(0,min(1,((x-a.x)*dx+(y-a.y)*dy)/length))
            px,py=a.x+t*dx,a.y+t*dy
            candidate=(math.hypot(px-x,py-y),px,py,math.atan2(dy,dx))
            if best is None or candidate[0]<best[0]:
                best=candidate
        return (best[1],best[2],best[3]) if best else (x,y,yaw)

    def adjacent(self, key, left):
        if key not in self.lanes:
            return None
        lane = self.lanes[key]
        border = lane.left_border if left else lane.right_border
        neighbor = lane.left_lane_id if left else lane.right_lane_id
        target = (key[0], neighbor)
        if target in self.lanes:
            opposite = self.lanes[target].right_border if left else self.lanes[target].left_border
            if border.type.name == "DASH_LINE" or (border.type.name in ("UNKNOWN", "NONE") and opposite.type.name == "DASH_LINE"):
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

    def update(self, x, y, yaw, objects, key, request_left, end_xy, ego_speed=0.0):
        if key is None or end_xy is None:
            return None
        _,_,yaw = self.lane_pose(key,x,y,yaw)
        if self.original_blocker:
            cars=[o for o in objects if o.type.name in ("CAR","TRUCK","BUS")]
            if cars:
                ox,oy=self.original_blocker
                nearby=min(cars,key=lambda o:math.hypot(o.pos_x-ox,o.pos_y-oy))
                if math.hypot(nearby.pos_x-ox,nearby.pos_y-oy)<1.8:
                    self.original_blocker=(nearby.pos_x,nearby.pos_y)
        if self.merging:
            remaining,side_error=world_to_vehicle_frame(x,y,yaw,*self.merge_end)
            continuation = key[0]!=self.destination[0] and abs(side_error)<1.2
            if remaining<0.6 and (key==self.destination or continuation):
                self.merging=False
                self.destination=key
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
        goal_fwd, goal_lat = world_to_vehicle_frame(x, y, yaw, *end_xy)
        rolling_return = returning and ego_speed > 4.0 and 7.0 < goal_fwd < 24.0
        if rolling_return:
            # 五次曲线的前段仍在本车道。用两车的公开速度检查车身开始重叠至完全并线的间距。
            duration = min(1.8, max(0.85, (goal_fwd-0.5)/ego_speed))
            for obj in objects:
                forward, side = world_to_vehicle_frame(x, y, yaw, obj.pos_x, obj.pos_y)
                if abs(side - shift) >= 2.0:
                    continue
                relative_speed = obj.vel_x*math.cos(yaw) + obj.vel_y*math.sin(yaw) - ego_speed
                enter_gap = forward + relative_speed*duration*0.40
                exit_gap = forward + relative_speed*duration
                if not (max(enter_gap, exit_gap)<-5.1 or min(enter_gap,exit_gap)>8.0):
                    return None
        elif any((-3.0 if returning else -9.0) < pos < (7 if returning else 17) for pos in traffic):
            return None
        ahead = [pos for pos in self.traffic(objects, x, y, yaw, 0) if pos > 0]
        # 同类车辆在这个 SDK 中可能共享 id。右侧车道的实际纵横向间距直接来自本帧。
        if returning and not rolling_return and target==self.origin and self.original_blocker:
            obstacle_ahead=world_to_vehicle_frame(x,y,yaw,*self.original_blocker)[0]
            if obstacle_ahead> -1.0:
                return None
        if returning and not rolling_return and any(-3.6 < pos < 32.0 for pos in traffic):
            return None
        if returning and ahead and min(ahead) < 23:
            return None
        # 目标是原车道或其延伸线时，才允许向右回归。
        if returning and (goal_lat > -width * 0.45 or goal_fwd < 4):
            return None
        if returning:
            visited={key,target}
            while target != self.origin and abs(goal_lat-shift)>width*0.48:
                other = self.adjacent(target,left=False)
                if other is None or other in visited:
                    break
                next_shift = shift-(lane.width+self.lanes[other].width)/2
                if abs(goal_lat-next_shift)>=abs(goal_lat-shift):
                    break
                if any(-6 < pos < 25 for pos in self.traffic(objects,x,y,yaw,next_shift)):
                    break
                visited.add(other)
                target,lane,shift=other,self.lanes[other],next_shift
        distance = (min(17, max(8, min(ahead, default=24) - 4.8)) if request_left
                    else min(8+2.0*abs(shift), max(8,goal_fwd-0.5)))
        transition = generate_smooth_lane_change(x, y, yaw, shift, distance, tail_straight_m=1)
        last = transition[-1]
        pts = lane.path_points
        idx = min(range(len(pts)), key=lambda i: math.hypot(pts[i].x-last.x, pts[i].y-last.y))
        forward = [(p.x,p.y) for p in pts[idx:] if world_to_vehicle_frame(last.x,last.y,yaw,p.x,p.y)[0] > 0.6]
        path = resample_polyline([(w.x,w.y) for w in transition] + forward)
        if request_left and self.origin is None:
            self.origin = key
            options=[]
            for obj in objects:
                fwd,lat=world_to_vehicle_frame(x,y,yaw,obj.pos_x,obj.pos_y)
                if obj.type.name in ("CAR","TRUCK","BUS") and fwd>0 and abs(lat)<2:
                    options.append((fwd,obj.pos_x,obj.pos_y))
            if options:
                _,ox,oy=min(options)
                self.original_blocker=(ox,oy)
        if target == self.origin:
            self.origin = None
            self.original_blocker = None
        self.merge_end = (last.x, last.y)
        self.destination = target
        self.merging = True
        return path
