"""港口训练运行器。通过官方接口获取道路、现场观测、授权与交付回执。"""
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.adapters.live_multiagent_bridge import LiveMultiAgentBridge
from src.adapters.schemas import GearMode, VehicleControlCmd
from src.driving.controllers import PurePursuitController, LateralParams
from src.driving.geometry import resample_polyline, world_to_vehicle_frame
from src.logistics.topology import PortEdge, PortNode, PortRoadNetwork, LogisticsVehicleRole


def make_network(roads):
    nodes, edges, starts, ends = {}, [], {}, {}
    for road in roads:
        for lane in road.lanes:
            points = [(p.x,p.y) for p in lane.path_points]
            dense = []
            for a,b in zip(points,points[1:]):
                pieces = max(1,math.ceil(math.dist(a,b)/4))
                dense.extend((a[0]+(b[0]-a[0])*i/pieces,a[1]+(b[1]-a[1])*i/pieces) for i in range(pieces))
            if not dense:
                continue
            dense.append(points[-1])
            keys = []
            for xy in dense:
                key = f"{road.id}/{lane.id}/{len(keys)}"
                nodes[key] = PortNode(key,*xy)
                if keys:
                    prev = nodes[keys[-1]]
                    edges.append(PortEdge(key,prev.node_id,key,math.dist((prev.x,prev.y),xy),
                                          road.id,bidirectional=False))
                keys.append(key)
            starts.setdefault(road.id,[]).append(keys[0])
            ends.setdefault(road.id,[]).append(keys[-1])
    for road in roads:
        for end in ends.get(road.id,[]):
            upstream = nodes[end]
            for successor in road.successor_ids:
                choices = starts.get(successor,[])
                if not choices:
                    continue
                def separation(key):
                    other=nodes[key]
                    return math.hypot(other.x-upstream.x,other.y-upstream.y)
                target = min(choices,key=separation)
                edges.append(PortEdge(f"{end}:{target}",end,target,separation(target),
                                      successor,bidirectional=False))
    return PortRoadNetwork(list(nodes.values()),edges)


def static_clearances(network, objects):
    """用官方公布的静态物体外廓评估车道中心线的通行余量。"""
    shapes=[]
    for obj in objects:
        if obj.category not in {"construction_barrier","warehouse","storage_tank","container","building","solid_obstacle","bollard","lamp_post"}:
            continue
        heading=-math.radians(obj.orientation_degrees.z)
        shapes.append((obj.position.x,obj.position.y,math.cos(heading),math.sin(heading),
                       obj.length_m/2,obj.width_m/2))
    for edge in network.edges.values():
        a,b=network.nodes[edge.u],network.nodes[edge.v]
        mx,my=(a.x+b.x)/2,(a.y+b.y)/2
        near=[shape for shape in shapes if abs(mx-shape[0])<shape[4]+shape[5]+edge.length_m/2+5
              and abs(my-shape[1])<shape[4]+shape[5]+edge.length_m/2+5]
        for x,y in ((a.x,a.y),(mx,my),(b.x,b.y)):
            for cx,cy,co,si,hl,hw in near:
                dx,dy=x-cx,y-cy
                gap=math.hypot(max(0,abs(dx*co+dy*si)-hl),max(0,abs(-dx*si+dy*co)-hw))
                edge.min_clear_width_m=min(edge.min_clear_width_m,2*gap)
    return shapes


def get_xy(obj):
    area=obj.uncertainty_region
    if area and area.shape.lower()=="rectangle" and area.minimum and area.maximum:
        return ((area.minimum.x+area.maximum.x)/2,(area.minimum.y+area.maximum.y)/2)
    if area and area.shape.lower() in ("circle","circular") and area.center:
        return (area.center.x,area.center.y)
    return (obj.position.x,obj.position.y) if obj.position is not None else None


def nearest(network,point):
    return min(network.nodes,key=lambda key: math.hypot(network.nodes[key].x-point[0], network.nodes[key].y-point[1]))


def intersection_approaches(roads, center):
    """利用公开车道的行驶方向与后继关系配对入口、同向对侧出口。"""
    incoming, outgoing = [], []
    for road in roads:
        # 东西向入口按道路命名的方向识别；场景世界轴可以旋转。
        if not road.id.upper().endswith(("_E","_W")):
            continue
        for lane in road.lanes:
            if len(lane.path_points)<2:
                continue
            a,b=lane.path_points[0],lane.path_points[-1]
            dx,dy=b.x-a.x,b.y-a.y
            norm=math.hypot(dx,dy)
            if norm<0.1:
                continue
            ux,uy=dx/norm,dy/norm
            local=(math.atan2(uy,ux),road.id)
            for ref,store,toward in ((b,incoming,1),(a,outgoing,-1)):
                vx,vy=center[0]-ref.x,center[1]-ref.y
                longitudinal=vx*ux+vy*uy
                lateral=abs(vx*uy-vy*ux)
                if longitudinal*toward>=0 and math.hypot(vx,vy)<21 and lateral<5:
                    radius=9.8 if toward==1 else 13.5
                    offset=longitudinal-toward*math.sqrt(max(1,radius**2-lateral**2))
                    store.append(((ref.x+ux*offset,ref.y+uy*offset),local,lateral))
    pairs=[]
    for entry,(heading,road_id),error in incoming:
        opposite=[q for q in outgoing if math.cos(heading-q[1][0])>0.85 and math.dist(entry,q[0])>16]
        if opposite:
            exit_lane=min(opposite,key=lambda q:q[2])
            pairs.append((entry,exit_lane[0],heading))
    return pairs


def mark_mutex_edges(network, center):
    for edge in network.edges.values():
        a,b=network.nodes[edge.u],network.nodes[edge.v]
        dx,dy=b.x-a.x,b.y-a.y
        u=max(0,min(1,((center[0]-a.x)*dx+(center[1]-a.y)*dy)/max(1e-6,dx*dx+dy*dy)))
        edge.is_central_mutex=math.hypot(a.x+u*dx-center[0],a.y+u*dy-center[1])<6.6


def route(network,xy,target,role,blocked,allow_cross):
    if not network.nodes:
        return []
    for edge in network.edges.values():
        if edge.road_name in blocked:
            network.mark_edge_closed(edge.edge_id)
    keys,_,_=network.shortest_path(nearest(network,xy),nearest(network,target),role,
                                   forbid_closed_zone=True,allow_central_mutex=allow_cross)
    if not keys:
        def candidates(point):
            by_distance=sorted(network.nodes,key=lambda k:math.hypot(network.nodes[k].x-point[0],network.nodes[k].y-point[1]))
            nearest_dist=math.hypot(network.nodes[by_distance[0]].x-point[0],network.nodes[by_distance[0]].y-point[1])
            return [k for k in by_distance[:8] if math.hypot(network.nodes[k].x-point[0],network.nodes[k].y-point[1])<=nearest_dist+3.0]
        starts,ends=candidates(xy),candidates(target)
        for start in starts:
            for end in ends:
                keys,_,_=network.shortest_path(start,end,role,forbid_closed_zone=True,allow_central_mutex=allow_cross)
                if keys:
                    break
            if keys:
                break
        if not keys:
            return []
    return resample_polyline([xy]+[(network.nodes[k].x,network.nodes[k].y) for k in keys]+[target])


def choose_survey_target(vid,xy,other_positions,points,explored,goals,network,role,blocked):
    """按可达路线、待观察道路数量和另一巡检车的位置分配视点。"""
    current=goals.get(vid)
    if current is not None and current not in explored:
        return points[current]
    available=[i for i in range(len(points)) if i not in explored and i not in goals.values()]
    if not available:
        return None
    def cost(index):
        point=points[index]
        overlap=max((max(0,36-math.dist(point,other)) for other in other_positions),default=0)
        return math.dist(xy,point)+overlap
    shortlist=sorted(available,key=cost)[:6]
    options=[]
    for index in shortlist:
        path=route(network,xy,points[index],role,blocked,False)
        if not path:
            continue
        gain=sum(math.dist(points[index],points[k])<=25 for k in available)
        options.append((path[-1].s_m/max(1,math.sqrt(gain))+cost(index)*0.15,index))
    if not options:
        return None
    index=min(options)[1]
    goals[vid]=index
    return points[index]


def run():
    from metacar_multiagent import ScenarioConnectionError
    from metacar_multiagent.api import ScenarioCommandError
    print(f"[Team_A Logistics | PID={os.getpid()}] 等待官方多车场景启动",flush=True)
    deadline=time.monotonic()+60
    while True:
        bridge=LiveMultiAgentBridge(timeout=0.8)
        try:
            bridge.__enter__()
            break
        except ScenarioConnectionError:
            if time.monotonic()>=deadline:
                raise
            time.sleep(0.3)
    try:
        static,task=bridge.get_static_and_task()
        api=bridge.api
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
        folder=ROOT/"experiments"/"runs"
        furniture=folder/f"port_{stamp}.json"
        furniture.write_text(json.dumps({"static":static.model_dump(mode="json"),"task":task.model_dump(mode="json")},ensure_ascii=False),encoding="utf-8")
        print(f"[已握手连接] 场景={task.scenario_name} 坐标系={static.coordinate_system} 道路={len(static.roads)} 任务={[o.objective_type for o in task.objectives]}",flush=True)
        network=make_network(static.roads)
        print(f"[道路网络] 节点={len(network.nodes)} 边={len(network.edges)}",flush=True)
        hardware=static_clearances(network,static.static_objects)
        fleet=static.vehicles
        print("[车辆角色] "+str([(v.vehicle_id,v.role) for v in fleet]),flush=True)
        signal_ids={v.vehicle_id for v in fleet if any(k in (v.role+" "+v.display_name).lower() for k in ("scout","inspect","signal","patrol","巡检","侦察"))}
        truck_ids={v.vehicle_id for v in fleet if any(k in (v.role+" "+v.display_name).lower() for k in ("truck","transport","carrier","cargo","运输", "卡车"))}
        vehicles={v.vehicle_id:v for v in fleet}
        trucks=sorted(truck_ids)
        paths={}
        keys={}
        survey_leader=None
        seen_block=None
        block_location=None
        block_detective=None
        seen_cross=None
        sweep_goals={}
        sweep_points=[]
        for road in static.roads:
            for lane in road.lanes:
                if len(lane.path_points)<2:
                    continue
                first,last=lane.path_points[0],lane.path_points[-1]
                midpoint=((first.x+last.x)/2,(first.y+last.y)/2)
                if all(math.dist(midpoint,p)>18 for p in sweep_points):
                    sweep_points.append(midpoint)
        explored=set()
        active_scan=False
        blocked_contacts={}
        controllers={v.vehicle_id:PurePursuitController(LateralParams(wheelbase_m=max(2.5,v.length_m*.59))) for v in fleet}
        last_attempt={}
        stuck_since={}
        backing_until={}
        turn_bias={}
        escape_count={}
        entered=set()
        passed=set()
        assignments={}
        intersection_center=None
        entrances=[]
        denied=set()
        # 同一官方计分会话允许恢复控制；只将重新握手后的事件纳入本次避障。
        previous_events=api.get_events(0)
        sequence=max((event.sequence for event in previous_events),default=0)
        recent_contact={}
        if sequence:
            print(f"[既有会话] 从平台事件序号 {sequence} 后继续",flush=True)
        t0=time.monotonic()
        log_path=folder/f"live_port_{stamp}.jsonl"
        with log_path.open("w",encoding="utf-8") as out:
            next_update=0.0
            movement_stamp=t0
            last_positions={}
            previous_phase=None
            last_printed_progress=None
            while time.monotonic()-t0<620:
                now=time.monotonic()
                state=api.get_task_state()
                objects=state.shared_task_objects
                key_obj=next((s for s in objects if s.object_type.lower()=="signal" and s.position and s.state.lower() not in ("verified","completed","confirmed","locked")),None)
                block=next((s for s in objects if s.object_type.lower()=="roadblock"),None)
                cross=next((s for s in objects if "intersection" in s.object_type.lower()),None)
                berths=sorted((s for s in objects if any(tag in s.object_type.lower() for tag in ("destination","berth","parking"))),key=lambda s:s.object_id)
                scanned=bool(block and (block.road_ids or block.state.lower() in ("blocked","scanned","completed")))
                blocked=set(bridge.extract_blocked_roads_from_task_state(state)["road_ids"])
                states=api.get_vehicle_states()
                progress=(state.phase,state.verified_signal_count,state.unlocked_destination_count)
                if previous_phase!=progress or any(v.vehicle_id not in last_positions or
                       math.dist(last_positions[v.vehicle_id],(v.pose.pos_x,v.pose.pos_y))>1 for v in states):
                    movement_stamp=now
                    previous_phase=progress
                    last_positions={v.vehicle_id:(v.pose.pos_x,v.pose.pos_y) for v in states}
                if now-movement_stamp>28:
                    print("[训练中止] 全队车辆位置及港口任务阶段连续28秒无进展",flush=True)
                    break
                if state.roadblock_active and not active_scan:
                    explored.clear()
                    sweep_goals.clear()
                    active_scan=True
                if sweep_points:
                    for scout in states:
                        if scout.vehicle_id not in signal_ids:
                            continue
                        sx,sy=scout.pose.pos_x,scout.pose.pos_y
                        heading=-math.radians(scout.pose.ori_z)
                        for i,point in enumerate(sweep_points):
                            dx,dy=point[0]-sx,point[1]-sy
                            distance=math.hypot(dx,dy)
                            if distance<4 or (distance<20 and dx*math.cos(heading)+dy*math.sin(heading)>0.5*distance):
                                explored.add(i)
                cmds={}
                for vehicle in states:
                    vid=vehicle.vehicle_id
                    if vid not in signal_ids and vid not in truck_ids:
                        cmds[vid]=VehicleControlCmd(gear=GearMode.PARKING,brake=0.35)
                        continue
                    obs=api.get_observation(vid)
                    role=LogisticsVehicleRole.SIGNAL_CAR if vid in signal_ids else LogisticsVehicleRole.TRUCK
                    xy=(vehicle.pose.pos_x,vehicle.pose.pos_y)
                    yaw=-math.radians(vehicle.pose.ori_z)
                    speed=abs(vehicle.speed_mps)
                    controls=VehicleControlCmd(gear=GearMode.PARKING,brake=0.35)
                    target=None
                    def interact(obj,action,payload=None):
                        k=(vid,obj.object_id,action)
                        if action not in task.allowed_actions or now-last_attempt.get(k,-1e9)<0.9:
                            return False
                        last_attempt[k]=now
                        res=bridge.execute_interact(vid,obj.object_id,action,payload)
                        out.write(json.dumps(res.__dict__,ensure_ascii=False)+"\n")
                        if res.granted:
                            print(f"[官方回执] {vid} {action} {obj.object_id} {res.message}",flush=True)
                        return res.granted
                    for visible in obs.visible_objects:
                        kind=visible.object_type.lower()
                        if kind=="roadblock" and state.roadblock_active:
                            if seen_block is None:
                                print(f"[路障可见] {vid} 首次看到 {visible.object_id}，距离 {visible.distance_m:.1f}m",flush=True)
                            seen_block=visible
                            if role==LogisticsVehicleRole.SIGNAL_CAR:
                                block_detective=vid
                            observed_xy=get_xy(visible)
                            if observed_xy:
                                block_location=observed_xy
                            elif visible.relative_position:
                                relative=visible.relative_position
                                block_location=(xy[0]+relative.x*math.cos(yaw)-relative.y*math.sin(yaw),
                                                xy[1]+relative.x*math.sin(yaw)+relative.y*math.cos(yaw))
                            if role==LogisticsVehicleRole.SIGNAL_CAR and visible.distance_m<=10 and not scanned:
                                interact(visible,"scan")
                        if "intersection" in kind and visible.position:
                            seen_cross=visible
                        if visible.observation_token and (vid,visible.observation_token) not in denied:
                            if interact(visible,"report_observation",{"observation_token":visible.observation_token}):
                                denied.add((vid,visible.observation_token))
                        if role==LogisticsVehicleRole.SIGNAL_CAR and key_obj and visible.object_id==key_obj.object_id and visible.distance_m<=7:
                            hint=visible.hint.strip()
                            match=re.search(r"(?:key|验证码|code)\s*[:=： ]+([A-Za-z0-9_-]+)",hint,re.I)
                            key=match[1] if match else hint if re.fullmatch(r"[A-Za-z0-9_-]+",hint) else None
                            if key:
                                interact(visible,"submit_key",{"key":key})
                    cross=cross or seen_cross
                    cx=get_xy(cross) if cross else None
                    if role==LogisticsVehicleRole.SIGNAL_CAR:
                        if key_obj and state.verified_signal_count<state.total_signal_count:
                            ordered=sorted((v for v in states if v.vehicle_id in signal_ids),key=lambda v: math.dist((v.pose.pos_x,v.pose.pos_y),get_xy(key_obj)))
                            if survey_leader is None and ordered:
                                survey_leader=ordered[0].vehicle_id
                            if survey_leader==vid:
                                target=get_xy(key_obj)
                            else:
                                others=[(v.pose.pos_x,v.pose.pos_y) for v in states if v.vehicle_id in signal_ids and v.vehicle_id!=vid]
                                target=choose_survey_target(vid,xy,others,sweep_points,explored,sweep_goals,network,role,blocked)
                        elif state.roadblock_active and not scanned:
                            if seen_block and block_location:
                                if block_detective is None:
                                    scouts=[v for v in states if v.vehicle_id in signal_ids]
                                    block_detective=min(scouts,key=lambda v:math.dist((v.pose.pos_x,v.pose.pos_y),block_location)).vehicle_id
                                if vid==block_detective:
                                    target=block_location
                            else:
                                others=[(v.pose.pos_x,v.pose.pos_y) for v in states if v.vehicle_id in signal_ids and v.vehicle_id!=vid]
                                target=choose_survey_target(vid,xy,others,sweep_points,explored,sweep_goals,network,role,blocked)
                        elif berths:
                            unresolved=[s for s in berths if s.information_level_index<3 and get_xy(s)]
                            if unresolved:
                                target=get_xy(unresolved[0])
                    elif scanned and cx:
                        if intersection_center!=cx:
                            intersection_center=cx
                            entrances=intersection_approaches(static.roads,cx)
                            mark_mutex_edges(network,cx)
                            print(f"[路口车道] 可用方向={len(entrances)}",flush=True)
                        if vid not in passed:
                            waiting=[truck for truck in trucks if truck not in passed]
                            if not waiting or vid!=waiting[0] or not entrances:
                                cmds[vid]=controls
                                continue
                            if vid not in assignments:
                                choices=[]
                                for pair in entrances:
                                    approach=route(network,xy,pair[0],role,blocked,False)
                                    if approach:
                                        choices.append((approach[-1].s_m,pair))
                                if choices:
                                    assignments[vid]=min(choices,key=lambda q:q[0])[1]
                            if vid in assignments:
                                entry,exit_lane,heading=assignments[vid]
                                if state.intersection_owner==vid:
                                    target=exit_lane
                                    ahead=(xy[0]-cx[0])*math.cos(heading)+(xy[1]-cx[1])*math.sin(heading)
                                    if math.dist(xy,cx)<=6:
                                        entered.add(vid)
                                    if vid in entered and ahead>6+vehicles[vid].length_m/2:
                                        if interact(cross,"release"):
                                            passed.add(vid)
                                else:
                                    target=entry
                                    if not state.intersection_owner and math.dist(xy,entry)<2.4 and 6<math.dist(xy,cx)<=12:
                                        interact(cross,"request_entry")
                        elif trucks.index(vid)<len(berths):
                            berth=berths[trucks.index(vid)]
                            if berth.information_level_index>=3:
                                target=get_xy(berth)
                                if target and math.dist(xy,target)<2.5 and speed<0.08:
                                    interact(berth,"deliver")
                    distance=math.dist(xy,target) if target else 0
                    stop_dist=3.5 if role==LogisticsVehicleRole.SIGNAL_CAR else 1.5
                    if target and distance>stop_dist:
                        signature=(target,tuple(sorted(blocked)),state.intersection_owner==vid)
                        if keys.get(vid)!=signature:
                            paths[vid]=route(network,xy,target,role,blocked,state.intersection_owner==vid)
                            keys[vid]=signature
                            print(f"[车辆路线] {vid} 目标={target} 路点={len(paths[vid])}",flush=True)
                        path=paths.get(vid)
                        if not path and vid in sweep_goals:
                            explored.add(sweep_goals.pop(vid))
                        if path:
                            steering,_=controllers[vid].compute_steering_cmd(*xy,yaw,speed,path,dt_s=0.1)
                            goal_v=min(3.4,math.sqrt(max(0,2*(distance-stop_dist))))
                            controls=VehicleControlCmd(gear=GearMode.DRIVE,steering=steering,throttle=0.16 if speed<goal_v else 0,brake=0.1 if speed>goal_v+0.2 else 0)
                    if role==LogisticsVehicleRole.TRUCK and cx and state.intersection_owner!=vid and math.dist(xy,cx)<8.2:
                        controls=VehicleControlCmd(gear=GearMode.PARKING,brake=0.4)
                    if controls.throttle>0:
                        for other in states:
                            if other.vehicle_id==vid:
                                continue
                            ahead,left=world_to_vehicle_frame(*xy,yaw,other.pose.pos_x,other.pose.pos_y)
                            separation=(vehicles[vid].length_m+vehicles[other.vehicle_id].length_m)/2
                            if 0<ahead<separation+1.1+speed*0.65 and abs(left)<2.3:
                                controls=VehicleControlCmd(gear=GearMode.DRIVE,brake=0.20)
                                break
                    if (controls.throttle>0 or now-recent_contact.get(vid,-1e9)<2.0) and speed<0.15 and target:
                        stuck_since.setdefault(vid,now)
                    elif speed>0.35 or not target:
                        stuck_since.pop(vid,None)
                    if now-stuck_since.get(vid,now)>4.0 and escape_count.get(vid,0)<3:
                        # 只有后方车身可用空间足够才短暂倒离，与路口授权独立。
                        safe=True
                        rear=vehicles[vid].length_m/2+1.0
                        rx,ry=xy[0]-rear*math.cos(yaw),xy[1]-rear*math.sin(yaw)
                        for hx,hy,co,si,hl,hw in hardware:
                            dx,dy=rx-hx,ry-hy
                            if math.hypot(max(0,abs(dx*co+dy*si)-hl),max(0,abs(-dx*si+dy*co)-hw))<vehicles[vid].width_m/2+0.2:
                                safe=False
                                break
                        if any(other.vehicle_id!=vid and math.dist((rx,ry),(other.pose.pos_x,other.pose.pos_y))<
                               vehicles[other.vehicle_id].length_m/2+1.1 for other in states):
                            safe=False
                        if safe and (role==LogisticsVehicleRole.SIGNAL_CAR or not cx or math.dist(xy,cx)>12):
                            backing_until[vid]=now+1.4
                            escape_count[vid]=escape_count.get(vid,0)+1
                            turn_bias[vid]=-0.3*controls.steering
                            keys.pop(vid,None)
                            if vid in sweep_goals:
                                explored.add(sweep_goals.pop(vid))
                            print(f"[局部避让] {vid} 前方受阻，检查后方空间并重新选路",flush=True)
                        stuck_since.pop(vid,None)
                    if now<backing_until.get(vid,0):
                        controls=VehicleControlCmd(gear=GearMode.REVERSE,throttle=0.08 if speed<1.0 else 0,
                                                   brake=0.06 if speed>1.2 else 0,steering=turn_bias.get(vid,0))
                    cmds[vid]=controls
                bridge.send_batch_controls(cmds)
                events=api.get_events(sequence)
                for event in events:
                    sequence=max(sequence,event.sequence)
                    out.write(event.model_dump_json()+"\n")
                    if event.event_type=="violation" and "collision" in event.message.lower():
                        recent_contact[event.vehicle_id]=now
                        blocked_contacts[event.message]=blocked_contacts.get(event.message,0)+1
                        if blocked_contacts[event.message] in (1,10):
                            print(f"[平台事件] {event.event_type} {event.message}",flush=True)
                    else:
                        print(f"[平台事件] {event.event_type} {event.message}",flush=True)
                if max(blocked_contacts.values(),default=0)>=40 and now-movement_stamp>15:
                    print("[训练中止] 同组车辆反复碰撞，停止此轮并保留事件记录",flush=True)
                    break
                if progress!=last_printed_progress:
                    print("[任务阶段对象] "+str([(o.object_id,o.object_type,o.state,get_xy(o)) for o in objects]),flush=True)
                    last_printed_progress=progress
                if now>=next_update:
                    positions=[(v.vehicle_id,round(v.pose.pos_x,1),round(v.pose.pos_y,1),round(v.speed_mps,2)) for v in states]
                    print(f"[运行监看] t={now-t0:.1f}s 阶段={state.phase} 信号={state.verified_signal_count}/{state.total_signal_count} 路口={state.intersection_owner} 位置={positions}",flush=True)
                    if now-t0<9:
                        print("[现场任务对象] "+str([(o.object_id,o.object_type,o.state,get_xy(o)) for o in objects]),flush=True)
                    out.write(json.dumps({"t":now-t0,"phase":state.phase,"signals":state.verified_signal_count,"vehicles":positions},ensure_ascii=False)+"\n")
                    next_update=now+8
                out.flush()
                if state.phase.lower() in ("finished","completed","failed","ended","settled"):
                    break
                time.sleep(max(0.01,0.11-(time.monotonic()-now)))
        print(f"[Team_A 实测审计] 多车运行耗时={time.monotonic()-t0:.2f}s 运行记录={log_path.name}",flush=True)
    except ScenarioCommandError as error:
        if "mission has ended" not in str(error).lower():
            raise
        print(f"[Team_A 实测审计] 官方计分已结束，等待客户端成绩单；本次控制耗时={time.monotonic()-t0:.2f}s",flush=True)
    except ScenarioConnectionError as error:
        print(f"[连接结束] {error}；成绩由训练客户端界面核验。",flush=True)
        if "log_path" in locals():
            print(f"[Team_A 实测审计] 多车连接结束，耗时={time.monotonic()-t0:.2f}s 运行记录={log_path.name}",flush=True)
    finally:
        try:
            bridge.__exit__(None,None,None)
        except ScenarioConnectionError:
            print("[连接结束] 场景已关闭控制通道。", flush=True)


if __name__=="__main__":
    run()
