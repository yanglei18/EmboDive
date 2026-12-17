"""Plus adapter invariants."""
from types import SimpleNamespace
from threading import Condition
from time import monotonic
import numpy as np
import pytest


@pytest.fixture
def camera(monkeypatch):
    from embodive.adapters.libero_plus import carry as native
    wrist=np.array([.14,0.,.30])
    loop=SimpleNamespace(cv=Condition(),finished=False,ready=True,actions=[0]*13,
                         ee=(wrist,None,None),start=monotonic(),cap=280)
    plant=SimpleNamespace(noise=9,snapshot=lambda:wrist.copy(),
                          render=lambda snapshot:dict(agentview_rgb=np.zeros((256,256,3),np.uint8),
                                                       agentview_depth=np.ones((256,256)),
                                                       wrist_rgb=np.ones((8,8,3),np.uint8),
                                                       wrist_depth=snapshot))
    cam=native.NativeCarry(loop,plant)
    image=(np.zeros((12,12,3),np.uint8),np.zeros((12,12)),1.2,1.2,np.zeros(2))
    cam.bind(image)
    monkeypatch.setattr(native,'verify_pick',lambda ref,cur,table,source,ee:
                        dict(state='departed',reason='table_exposed',position=ee[0]))
    return cam,image


def test_separation_reference_and_sample_time(camera):
    cam,image=camera
    m=cam.monitor
    image[0][:]=10
    assert not m.reference[0].any() and not m.reference[0].flags.writeable
    source=dict(name='milk',xy=np.zeros(2))
    m.begin(source,0.)
    m.update('carry',cam.loop.ee)
    assert cam.waiting is None
    cam.loop.ee[0][0]=.16
    m.update('carry',cam.loop.ee)
    job=cam.take()
    cam.loop.ee[0][0]=.28
    cam.loop.actions.append(0)
    cam.resolve(job,lambda obs,xy,d:image)
    m.update('lower',cam.loop.ee)
    row=m.events[-1]
    assert row['position']==.16 and row['captured_step']==13 and row['age_steps']==1
    assert row['attempt_id']==1 and m.state=='departed'


def test_late_capture_cannot_cross_attempt(camera):
    cam,image=camera
    m=cam.monitor
    cam.loop.ee[0][0]=.25
    m.begin(dict(name='milk',xy=np.zeros(2)),0.)
    m.update('carry',cam.loop.ee)
    old=cam.take()
    m.begin(dict(name='bowl',xy=np.zeros(2)),0.)
    assert m.events[-2]['reason']=='missed_window'
    cam.resolve(old,lambda obs,xy,d:image)
    assert old[2].cancelled() and cam.records[0]['discarded'] and m.state=='unknown'
    m.update('carry',cam.loop.ee)
    assert cam.records[-1]['attempt_id']==2
    cam.finish()
    assert cam.pending.cancelled()


def test_reject_rebound_reference_and_premature_job(camera):
    cam,image=camera
    with pytest.raises(RuntimeError):
        cam.bind(image)
    cam.loop.ready=False
    cam.loop.ee[0][0]=.17
    cam.monitor.begin(dict(name='milk',xy=np.zeros(2)),0.)
    with pytest.raises(RuntimeError):
        cam.monitor.update('carry',cam.loop.ee)
