"""Controller seam tests. No model, GPU or simulator required."""
from time import monotonic
import numpy as np
import pytest

from embodive.control import DOWN


@pytest.fixture
def clock():
    from embodive.adapters.libero_plus.clock import ServoLoop
    ee = (np.array([.05,.01,.30]), DOWN.as_quat(), .08)
    loop = ServoLoop(monotonic(),ee,100,lambda cmd,pending:ee,period=.005)
    loop.worker.start()
    try:
        yield loop
    finally:
        loop.stop()
        loop.worker.join(1)
        assert not loop.worker.is_alive()


def test_no_unconfirmed_command_and_stale_frame(clock):
    c = clock
    c.send(('start',monotonic(),None))
    assert c.update(3,[.1,.03],True)
    assert not c.update(2,[-.1,-.03],False)
    with pytest.raises(RuntimeError):
        c.step('descend',np.ones(7))
    with pytest.raises(ValueError):
        c.confirm()
    with c.cv:
        assert c.cv.wait_for(lambda:len(c.actions)>=2,1)
        assert c.actions[-1]['phase']=='preview_target'
        assert all(x['cmd'][2]>=0 and x['cmd'][-1]==-1 for x in c.actions)
    c.send(('done',monotonic(),'PLACE|milk|IN|basket'))
    assert not c.update(4,[.1,.02],True)
    c.confirm()
    c.step('close',np.r_[np.zeros(6),1.])
    with c.cv:
        assert c.cv.wait_for(lambda:c.actions[-1]['phase']=='observe_hold',1)
        cmd = c.actions[-1]['cmd']
        assert cmd[-1]==1 and np.all(cmd[:6]==0)
        assert sum(x['phase']=='close' for x in c.actions)==1


def test_inference_failure_disarms_and_wakes_waiter(clock):
    c=clock
    c.stop(TimeoutError('simulated timeout'))
    c.send(('done',monotonic(),'late'))
    assert c.reply is None and not c.actions
    with pytest.raises(TimeoutError):
        c.confirm()


def test_holds_consume_real_budget(clock):
    c=clock
    c.cap=3
    c.send(('start',monotonic(),None))
    c.worker.join(1)
    assert c.finished and len(c.actions)==3
    assert all(a['phase']=='observe_hold' for a in c.actions)
    c.send(('done',monotonic(),'late'))
    assert not c.ready and c.reply is None
