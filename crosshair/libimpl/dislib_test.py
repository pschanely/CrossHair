import dis

import pytest

pytest.importorskip("hypothesis")

import crosshair.core_and_libs  # noqa: F401 -- ensure patches/plugins load
from crosshair.core import realize
from crosshair.libimpl.builtinslib import proxy_for_type
from crosshair.tracers import ResumedTracing


@pytest.mark.parametrize("jump_value", [None, False, True])
def test_stack_effect_realizes_optional_jump_argument(space, jump_value):
    opcode = dis.opmap["POP_JUMP_IF_FALSE"]
    with ResumedTracing():
        if jump_value is None:
            jump = None
        else:
            jump = proxy_for_type(bool, "jump")
            space.add(jump == jump_value)
        result = dis.stack_effect(opcode, 0, jump=jump)
    assert realize(result) == dis.stack_effect(opcode, 0, jump=jump_value)
