"""把公开 SDK 的车道虚线与车道中心线接入现有换道规划器。"""
import math

from src.driving.geometry import resample_polyline, world_to_vehicle_frame
from src.planning.road_graph import generate_smooth_lane_change


class LiveLaneChange:
    def __init__(self, roads):
        self.lanes = {}
        self.successors = {}
        self.origin_lanes = set()
        self.clearance_path = []
        self.stationary_left_attempt = None
        self.body_size = (4.814,2.18)
        for road in roads:
            self.successors[road.id]=tuple(getattr(road,"successor_ids",()))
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

    def continuation_lanes(self, key, reach=130.0):
        """沿官方后继道路衔接同向、中心线连续的车道，避免跨路段突然切回原车道。"""
        chain=[key]
        distance=0.0
        while distance<reach:
            source=self.lanes[chain[-1]]
            a,b=source.path_points[-2:]
            heading=math.atan2(b.y-a.y,b.x-a.x)
            choices=[]
            for rid in self.successors.get(chain[-1][0],()):
                for candidate,near in self.lanes.items():
                    if candidate[0]!=rid or candidate in chain:
                        continue
                    c,d=near.path_points[:2]
                    gap=math.hypot(b.x-c.x,b.y-c.y)
                    turn=abs(math.remainder(math.atan2(d.y-c.y,d.x-c.x)-heading,2*math.pi))
                    if gap<0.42*min(source.width,near.width) and turn<0.55:
                        choices.append((gap+turn,candidate))
            if not choices:
                break
            nxt=min(choices)[1]
            chain.append(nxt)
            pts=self.lanes[nxt].path_points
            distance+=sum(math.hypot(q.x-p.x,q.y-p.y) for p,q in zip(pts,pts[1:]))
        return chain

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

    def path_is_clear(self, path, objects):
        """对候选轨迹逐姿态检查车身外廓；低速绕行只使用实时观测到的静止车群。"""
        if not path:
            return False
        ego_l,ego_w=self.body_size
        near=[]
        for obj in objects:
            if obj.type.name not in ("CAR","TRUCK","BUS","MOTORCYCLE","STATIC","ROAD_OBSTACLE"):
                continue
            if min(math.hypot(obj.pos_x-w.x,obj.pos_y-w.y) for w in path[::4])>15:
                continue
            if math.hypot(obj.vel_x,obj.vel_y)>0.35:
                return False
            yaw=-math.radians(getattr(obj,"ori_z",0.0))
            near.append((obj.pos_x,obj.pos_y,yaw,max(0.5,getattr(obj,"length",0.0) or 4.8)/2,
                         max(0.4,getattr(obj,"width",0.0) or 2.1)/2))
        hl,hw=ego_l/2+0.2,ego_w/2+0.14
        for wp in path:
            cy,sy=math.cos(wp.yaw_rad),math.sin(wp.yaw_rad)
            for ox,oy,angle,ol,ow in near:
                dx,dy=ox-wp.x,oy-wp.y
                if abs(dx)+abs(dy)>2*(hl+hw+ol+ow):
                    continue
                co,si=math.cos(angle),math.sin(angle)
                c,s=abs(cy*co+sy*si),abs(sy*co-cy*si)
                if (abs(dx*cy+dy*sy)<hl+ol*c+ow*s and abs(-dx*sy+dy*cy)<hw+ol*s+ow*c
                        and abs(dx*co+dy*si)<ol+hl*c+hw*s and abs(-dx*si+dy*co)<ow+hl*s+hw*c):
                    return False
        return True

    def _stationary_left_path(self, x, y, yaw, key, objects, front_gap):
        """在静止车群中按实测外廓选择向左绕行的起点与长度。"""
        target = self.adjacent(key, left=True)
        if target is None or not 6.0 < front_gap < 26.0:
            return None, None
        tx, ty, _ = self.lane_pose(target, x, y, yaw)
        _, shift = world_to_vehicle_frame(x, y, yaw, tx, ty)
        if not 2.0 < shift < 5.0:
            return None, None
        nearby = tuple(sorted((round(o.pos_x, 1), round(o.pos_y, 1),
                               round(o.vel_x, 1), round(o.vel_y, 1))
                              for o in objects if math.hypot(o.pos_x - x, o.pos_y - y) < 33))
        signature = (key, round(x * 4), round(y * 4), nearby)
        if signature == self.stationary_left_attempt:
            return None, None
        self.stationary_left_attempt = signature
        heading = (math.cos(yaw), math.sin(yaw))
        for length in (17.0, 15.0, 13.0, 11.0, 9.0, 8.0, 7.5):
            for lead in (0.0, 0.8, 1.5, 2.5, 3.5):
                sx, sy = x + lead * heading[0], y + lead * heading[1]
                bend = generate_smooth_lane_change(sx, sy, yaw, shift, length, tail_straight_m=3)
                pts = ([(x, y)] if lead > 0.0 else []) + [(wp.x, wp.y) for wp in bend]
                path = resample_polyline(pts)
                if max(abs(wp.curvature) for wp in path) <= 0.26 and self.path_is_clear(path, objects):
                    return target, path
        return None, None

    def update(self, x, y, yaw, objects, key, request_left, end_xy, ego_speed=0.0):
        if key is None or end_xy is None:
            return None
        lane_x,lane_y,lane_heading=self.lane_pose(key,x,y,yaw)
        yaw_error=abs(math.remainder(yaw-lane_heading,2*math.pi))
        yaw=lane_heading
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
                self.clearance_path=[]
                self.destination=key
        aligned = (math.hypot(lane_x - x, lane_y - y) < 0.55 and yaw_error < 0.18)
        within_merge = self.merging and self.clearance_path and key == self.destination
        parked_cars = sum(o.type.name in ("CAR", "TRUCK", "BUS") and math.hypot(o.pos_x - x, o.pos_y - y) < 33 for o in objects)
        forward = [d for d in self.traffic(objects, x, y, yaw, 0) if d > 0]
        front_gap = min(forward, default=math.inf)
        left_target, left_path = None, None
        if ego_speed < 4.5 and parked_cars >= 2 and aligned and (not self.merging or within_merge):
            left_target, left_path = self._stationary_left_path(x, y, yaw, key, objects, front_gap)
        if self.merging and not left_path:
            return None
        if left_path:
            request_left=True
        returning = not request_left and self.origin is not None and key != self.origin
        if not request_left and not returning:
            return None
        target=left_target or self.adjacent(key,left=request_left)
        if target is None:
            return None
        lane = self.lanes[target]
        width = (self.lanes[key].width + lane.width) / 2
        shift = width if request_left else -width
        traffic = self.traffic(objects, x, y, yaw, shift)
        goal_fwd, goal_lat = world_to_vehicle_frame(x, y, yaw, *end_xy)
        return_length = max(8+2.0*abs(shift),ego_speed*math.sqrt(5.8*abs(shift)/2.5))
        rolling_return = returning and ego_speed > 4.0 and 7.0 < goal_fwd < return_length+12
        ahead=forward
        guided=left_path
        if returning and parked_cars>=3 and goal_lat < -width*0.45 and 7.0<front_gap<32 and ego_speed<5.0:
            for length in (18.0,15.0,12.0,10.0):
                if length>goal_fwd-0.5:
                    continue
                candidate=generate_smooth_lane_change(x,y,yaw,shift,length,tail_straight_m=3.0)
                if self.path_is_clear(candidate,objects):
                    guided=candidate
                    break
        if rolling_return and guided is None:
            # 五次曲线的前段仍在本车道。用两车的公开速度检查车身开始重叠至完全并线的间距。
            duration = max(0.6,min(return_length,goal_fwd-0.5)/ego_speed)
            for obj in objects:
                forward, side = world_to_vehicle_frame(x, y, yaw, obj.pos_x, obj.pos_y)
                if abs(side - shift) >= 2.0:
                    continue
                relative_speed = obj.vel_x*math.cos(yaw) + obj.vel_y*math.sin(yaw) - ego_speed
                enter_gap = forward + relative_speed*duration*0.40
                exit_gap = forward + relative_speed*duration
                if not (max(enter_gap, exit_gap)<-5.1 or min(enter_gap,exit_gap)>8.0):
                    return None
        elif guided is None and any((-3.0 if returning else -9.0) < pos < (7 if returning else 17) for pos in traffic):
            return None
        # 同类车辆在这个 SDK 中可能共享 id。右侧车道的实际纵横向间距直接来自本帧。
        if returning and guided is None and not rolling_return and target in self.origin_lanes and self.original_blocker:
            obstacle_ahead=world_to_vehicle_frame(x,y,yaw,*self.original_blocker)[0]
            if obstacle_ahead> -1.0:
                return None
        return_lookahead = min(max(32.0, goal_fwd + 2.0), 48.0) if (parked_cars >= 2 and front_gap > 35.0) else 32.0
        if returning and guided is None and not rolling_return and any(-3.6 < pos < return_lookahead for pos in traffic):
            return None
        if returning and guided is None and ahead and min(ahead) < 23:
            return None
        # 目标是原车道或其延伸线时，才允许向右回归。
        if returning and (goal_lat > -width * 0.45 or goal_fwd < 4):
            return None
        if returning and guided is None:
            visited={key,target}
            while target not in self.origin_lanes and abs(goal_lat-shift)>width*0.48:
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
                    else min(return_length, max(8, goal_fwd - 0.5)))
        transition = guided or generate_smooth_lane_change(x, y, yaw, shift, distance, tail_straight_m=1)
        self.clearance_path=guided or []
        last = transition[-1]
        pts = [p for lane_key in self.continuation_lanes(target) for p in self.lanes[lane_key].path_points]
        idx = min(range(len(pts)), key=lambda i: math.hypot(pts[i].x-last.x, pts[i].y-last.y))
        continuation=[(p.x,p.y) for p in pts[idx:] if world_to_vehicle_frame(last.x,last.y,yaw,p.x,p.y)[0]>0.6]
        path=resample_polyline([(wp.x,wp.y) for wp in transition]+continuation)
        if request_left and self.origin is None:
            self.origin = key
            self.origin_lanes=set(self.continuation_lanes(key))
            options=[]
            for obj in objects:
                fwd,lat=world_to_vehicle_frame(x,y,yaw,obj.pos_x,obj.pos_y)
                if obj.type.name in ("CAR","TRUCK","BUS") and fwd>0 and abs(lat)<2:
                    options.append((fwd,obj.pos_x,obj.pos_y))
            if options:
                _,ox,oy=min(options)
                self.original_blocker=(ox,oy)
        if target in self.origin_lanes:
            self.origin = None
            self.origin_lanes.clear()
            self.original_blocker = None
        self.merge_end = (last.x, last.y)
        self.destination = target
        self.merging = True
        return path
