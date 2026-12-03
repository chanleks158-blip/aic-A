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
