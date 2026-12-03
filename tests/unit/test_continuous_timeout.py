from types import SimpleNamespace

from scripts.run_urban_live import _extract_xy_path, _platform_timeout_reset


def test_delayed_spawn_after_element_change_is_not_a_timeout():
    assert not _platform_timeout_reset(200, 0, 200, 0.2, True)
    assert not _platform_timeout_reset(10, 0, 200, 10, True)
    assert _platform_timeout_reset(199.97, 0, 200, 199.99, True)
    assert not _platform_timeout_reset(199.97, 200, 200, 199.99, False)


def test_continuous_route_uses_recommended_branch_at_shared_position():
    horizontal=[SimpleNamespace(x=i,y=0) for i in range(25)]
    vertical=[SimpleNamespace(x=0,y=i) for i in range(25)]
    static=SimpleNamespace(route=horizontal+vertical,sub_scenes=["first","second"])
    msg=SimpleNamespace(trajectory=vertical[:18])
    path=_extract_xy_path(static,msg)
    assert path[-25:] == [(0,i) for i in range(25)]
    assert path.count((0,0)) == 1

def test_retry_frame_with_old_trajectory_selects_route_at_actual_pose():
    first = [SimpleNamespace(x=x, y=0) for x in range(110)]
    second = [SimpleNamespace(x=x, y=180) for x in range(110)]
    static = SimpleNamespace(route=first+second, sub_scenes=["first", "second"])
    stale = SimpleNamespace(trajectory=second[35:53])
    path = _extract_xy_path(static, stale, (35, 0, 0))
    assert (35, 0) in path[:16]
    assert _extract_xy_path(static, stale, (1000, 1000, 0)) == []


def test_border_clearance_uses_parallel_solid_lines():
    from types import SimpleNamespace as NS
    from src.driving.lane_clearance import LaneClearance
    def border(y,kind):
        return NS(type=NS(name=kind),path_points=[NS(x=-10,y=y),NS(x=10,y=y)])
    lane=NS(left_border=border(1.25,"SIDE_LINE"),right_border=border(-2.0,"DASH_LINE"))
    margins=LaneClearance([NS(lanes=[lane])])
    lo,hi=margins.limits(NS(x=0,y=0,yaw_rad=0,curvature=0),1.09)
    assert lo==-0.45 and -0.19<hi<-0.17
