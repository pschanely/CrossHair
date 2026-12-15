import dis

from crosshair.core import register_patch, with_realized_args


def make_registrations():
    register_patch(dis.stack_effect, with_realized_args(dis.stack_effect))
