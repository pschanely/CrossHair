import dis
import functools
import gc
import sys

import pytest

import _crosshair_tracers
from crosshair.tracers import (
    _NORMAL_CALLABLE_TYPES,
    _SELFLESS_CALLABLE_TYPES,
    COMPOSITE_TRACER,
    SYS_MONITORING_TOOL_ID,
    CompositeTracer,
    CoverageTracingModule,
    DeadlineCheck,
    NoTracing,
    PatchingModule,
    PushedModule,
    ResumedTracing,
    TraceSwap,
    TracingModule,
    is_tracing,
)


def overridefn(*a, **kw):
    assert a[0] == 42
    return 2


def examplefn(x: int, *a, **kw) -> int:
    return 1


def overridemethod(*a, **kw):
    assert a[1] == 42
    return 2


def overridecallable(*a, **kw):
    assert isinstance(a[0], CallableExample)
    return 2


class Example:
    def example_method(self, a: int, **kw) -> int:
        return 1


class CallableExample:
    def __call__(self) -> int:
        return 1


tracer = CompositeTracer()

tracer.push_module(
    PatchingModule(
        {
            examplefn: overridefn,
            Example.__dict__["example_method"]: overridemethod,
            CallableExample.__dict__["__call__"]: overridecallable,
            tuple.__len__: (lambda a: 42),
        }
    )
)


@pytest.fixture(autouse=True)
def check_tracer_state():
    assert not is_tracing()
    assert not tracer.ctracer.enabled()
    yield None
    assert not is_tracing()
    assert not tracer.ctracer.enabled()


def test_CALL_FUNCTION():
    with tracer:
        assert examplefn(42) == 2


def test_CALL_FUNCTION_KW():
    with tracer:
        assert examplefn(42, option=1) == 2


def test_CALL_FUNCTION_EX():
    with tracer:
        a = (42, 1, 2, 3)
        assert examplefn(*a, option=1) == 2


def test_CALL_METHOD():
    with tracer:
        assert Example().example_method(42) == 2


def test_CALLABLE_INSTANCE():
    with tracer:
        assert CallableExample()() == 2


def test_trace_call_only_modules_skip_python_trace_op(monkeypatch):
    local_tracer = CompositeTracer()

    class TraceCallOnlyModule(TracingModule):
        call_count = 0

        def trace_call(self, frame, fn, binding_target):
            self.call_count += 1
            return None

    mod = TraceCallOnlyModule()
    local_tracer.push_module(mod)

    def fail_trace_op(self, frame, codeobj, opcodenum):
        raise AssertionError("base trace_op should be handled in C")

    monkeypatch.setattr(TracingModule, "trace_op", fail_trace_op)
    with local_tracer:
        assert examplefn(42) == 1

    assert mod.call_count


def test_override_method_in_c():
    with tracer:
        assert (1, 2, 3).__len__() == 42


def _normalize_call_target(target):
    return _crosshair_tracers.normalize_call_target(
        target,
        _SELFLESS_CALLABLE_TYPES,
        _NORMAL_CALLABLE_TYPES,
    )


def test_normalize_bound_method_target():
    example = Example()

    target, binding_target = _normalize_call_target(example.example_method)

    assert target is Example.example_method
    assert binding_target is example


def test_normalize_callable_instance_target():
    example = CallableExample()

    target, binding_target = _normalize_call_target(example)

    assert target is CallableExample.__call__
    assert binding_target is example


def test_normalize_c_bound_method_target():
    example = (1, 2, 3)

    target, binding_target = _normalize_call_target(example.__len__)

    assert target is tuple.__len__
    assert binding_target is example


def test_normalize_super_bound_c_method_target():
    class TupleWithStr(tuple):
        def __str__(self):
            return "overridden"

    example = TupleWithStr()

    target, binding_target = _normalize_call_target(
        super(TupleWithStr, example).__str__
    )

    assert target is object.__dict__["__str__"]
    assert binding_target is example


@pytest.mark.parametrize(
    "target",
    [
        type.__new__,
        object.__new__,
        tuple.__new__,
        object.__init_subclass__,
        object.__subclasshook__,
        dict.fromkeys,
    ],
)
def test_normalize_call_target_leaves_class_methods_of_builtins_unbound(target):
    normalized, binding_target = _normalize_call_target(target)

    assert normalized == target
    assert binding_target is None


def test_normalize_call_target_binds_metaclass_methods_of_types():
    target, binding_target = _normalize_call_target(int.mro)

    assert target is type.__dict__["mro"]
    assert binding_target is int


def test_normalize_call_target_propagates_type_lookup_errors():
    class ExplodingDescriptor:
        def __get__(self, obj, owner=None):
            raise RuntimeError("type-level lookup failed")

    class ExplodingType:
        exploding = ExplodingDescriptor()

    class BoundLikeTarget:
        __name__ = "exploding"

        def __init__(self, bound_self):
            self.__self__ = bound_self

    with pytest.raises(RuntimeError, match="type-level lookup failed"):
        _normalize_call_target(BoundLikeTarget(ExplodingType()))


def test_normalize_call_target_refcounts_dont_leak():
    method_example = Example()
    callable_example = CallableExample()
    c_method_example = (1, 2, 3)
    method_example_base = sys.getrefcount(method_example)
    callable_example_base = sys.getrefcount(callable_example)
    c_method_example_base = sys.getrefcount(c_method_example)
    method_base = sys.getrefcount(Example.example_method)
    call_base = sys.getrefcount(CallableExample.__call__)
    c_method_base = sys.getrefcount(tuple.__len__)

    for _ in range(1000):
        _normalize_call_target(method_example.example_method)
        _normalize_call_target(callable_example)
        _normalize_call_target(c_method_example.__len__)

    gc.collect()
    assert sys.getrefcount(method_example) == method_example_base
    assert sys.getrefcount(callable_example) == callable_example_base
    assert sys.getrefcount(c_method_example) == c_method_example_base
    assert sys.getrefcount(Example.example_method) == method_base
    assert sys.getrefcount(CallableExample.__call__) == call_base
    assert sys.getrefcount(tuple.__len__) == c_method_base


def test_no_tracing():
    with tracer:
        # TraceSwap(tracer.ctracer, True) is the same as NoTracing() for `tracer`:
        with TraceSwap(tracer.ctracer, True):
            assert (1, 2, 3).__len__() == 3


def test_measure_fn_coverage() -> None:
    def called_by_foo(x: int) -> int:
        return x

    def foo(x: int) -> int:
        if called_by_foo(x) < 50:
            return x
        else:
            return (x - 50) + (called_by_foo(2 + 1) > 3) + -abs(x)

    def calls_foo(x: int) -> int:
        return foo(x)

    cov1 = CoverageTracingModule(foo)
    cov2 = CoverageTracingModule(foo)
    cov3 = CoverageTracingModule(foo)
    with COMPOSITE_TRACER:
        with PushedModule(cov1):
            calls_foo(5)

        with PushedModule(cov2):
            calls_foo(100)

        with PushedModule(cov3):
            calls_foo(5)
            calls_foo(100)

        assert 0.4 > cov1.get_results().opcode_coverage > 0.1
        assert 0.95 > cov2.get_results().opcode_coverage > 0.6
        # Note that we can't get 100% - there's an extra "return None"
        # at the end that's unreachable.
        assert cov3.get_results().opcode_coverage > 0.85


def test_measure_coverage_of_previously_traced_fn() -> None:
    def foo(x: int) -> int:
        y = x * 2
        return y + 1

    cov = CoverageTracingModule(foo)
    with COMPOSITE_TRACER:
        foo(1)
        with PushedModule(cov):
            foo(1)
    assert cov.get_results().opcode_coverage > 0.85


needs_sys_monitoring = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="sys.monitoring is 3.12+"
)


def _local_events_for(fn):
    return sys.monitoring.get_local_events(SYS_MONITORING_TOOL_ID, fn.__code__)


def _free_monitoring_tool_id():
    for tool_id in range(6):
        if (
            tool_id != SYS_MONITORING_TOOL_ID
            and sys.monitoring.get_tool(tool_id) is None
        ):
            return tool_id
    pytest.skip("no free sys.monitoring tool id")


@needs_sys_monitoring
def test_only_traced_code_gets_local_events():
    def helper(x):
        return x + 1

    with COMPOSITE_TRACER:
        with NoTracing():
            helper(1)
            assert _local_events_for(helper) == 0
        helper(1)
        assert _local_events_for(helper) == sys.monitoring.events.INSTRUCTION


@needs_sys_monitoring
def test_resumed_tracing_in_untraced_frame_intercepts_calls():
    def entered_without_tracing():
        with ResumedTracing():
            return examplefn(42)

    with COMPOSITE_TRACER, PushedModule(PatchingModule({examplefn: overridefn})):
        with NoTracing():
            assert examplefn(42) == 1
            assert entered_without_tracing() == 2


def passthrough(fn):
    @functools.wraps(fn)
    def wrapper(*a):
        return fn(*a)

    return wrapper


def another_passthrough(fn):
    @functools.wraps(fn)
    def another_wrapper(*a):
        return fn(*a)

    return another_wrapper


def add_ten(x):
    return examplefn(x) + 10


def add_hundred(x):
    return examplefn(x) + 100


@pytest.mark.parametrize(
    "patch", [passthrough(add_ten), another_passthrough(passthrough(add_ten))]
)
def test_wrapped_patch_can_call_original(patch):
    with COMPOSITE_TRACER, PushedModule(PatchingModule({examplefn: patch})):
        assert examplefn(42) == 11


def test_stacked_wrapped_patches_each_call_the_next_layer():
    patching = PatchingModule({examplefn: passthrough(add_ten)})
    patching.add({examplefn: another_passthrough(add_hundred)})
    with COMPOSITE_TRACER, PushedModule(patching):
        assert examplefn(42) == 111


def test_patch_can_wrap_the_patch_below_it():
    patching = PatchingModule({examplefn: add_ten})
    patching.add({examplefn: passthrough(add_ten)})
    with COMPOSITE_TRACER, PushedModule(patching):
        assert examplefn(42) == 11


def test_patch_can_wrap_a_patch_further_below():
    patching = PatchingModule({examplefn: add_ten})
    patching.add({examplefn: add_hundred})
    upper = passthrough(add_ten)
    patching.add({examplefn: upper})
    with COMPOSITE_TRACER, PushedModule(patching):
        assert examplefn(42) == 11
    patching.pop({examplefn: upper})
    with COMPOSITE_TRACER, PushedModule(patching):
        assert examplefn(42) == 111


def test_pop_removes_wrapped_patches():
    lower, upper = passthrough(add_ten), another_passthrough(add_hundred)
    patching = PatchingModule({examplefn: lower})
    nextfn, overrides = dict(patching.nextfn), dict(patching.overrides)
    patching.add({examplefn: upper})
    assert len(patching.nextfn) == 4
    patching.pop({examplefn: upper})
    assert patching.nextfn == nextfn
    assert patching.overrides == overrides
    patching.pop({examplefn: lower})
    assert patching.nextfn == {}
    assert patching.overrides == {examplefn: examplefn}


def test_pop_getattr_patch_while_tracing():
    def patch(obj, name, *default):
        return getattr(obj, name, *default)

    patching = PatchingModule({getattr: patch})
    with COMPOSITE_TRACER, PushedModule(patching):
        patching.pop({getattr: patch})
    assert patching.nextfn == {}
    assert patching.overrides == {getattr: getattr}


def test_recursive_calls_of_wrapped_original_are_intercepted():
    calls = []

    def countdown(n):
        return 0 if n == 0 else countdown(n - 1)

    @functools.wraps(countdown)
    def patch(n):
        calls.append(n)
        return countdown(n)

    patching = PatchingModule({countdown: lambda n: countdown(n)})
    patching.add({countdown: patch})
    with COMPOSITE_TRACER, PushedModule(patching):
        countdown(2)
    assert calls == [2, 1, 0]


@needs_sys_monitoring
def test_generator_resumed_under_tracing_intercepts_calls():
    def gen():
        yield examplefn(42)
        yield examplefn(42)

    with COMPOSITE_TRACER, PushedModule(PatchingModule({examplefn: overridefn})):
        with NoTracing():
            it = gen()
            assert next(it) == 1
        assert next(it) == 2


@needs_sys_monitoring
@pytest.mark.parametrize("other_tool_result", [None, "DISABLE"])
def test_interception_alongside_line_and_start_monitoring_tool(other_tool_result):
    monitoring = sys.monitoring
    events = monitoring.events
    other_tool = _free_monitoring_tool_id()
    result = monitoring.DISABLE if other_tool_result == "DISABLE" else None

    def other_callback(*a):
        return result

    def entered_without_tracing():
        with ResumedTracing():
            return examplefn(42)

    def format_twice(a):
        return f"{a}-{a!r}"

    monitoring.use_tool_id(other_tool, "test-coverage")
    monitoring.register_callback(other_tool, events.LINE, other_callback)
    monitoring.register_callback(other_tool, events.PY_START, other_callback)
    monitoring.set_events(other_tool, events.LINE | events.PY_START)
    try:
        with COMPOSITE_TRACER, PushedModule(PatchingModule({examplefn: overridefn})):
            assert examplefn(42) == 2
            assert format_twice(7) == "7-7"
            with NoTracing():
                assert entered_without_tracing() == 2
            assert examplefn(42) == 2
            assert format_twice(7) == "7-7"
    finally:
        monitoring.set_events(other_tool, 0)
        monitoring.register_callback(other_tool, events.LINE, None)
        monitoring.register_callback(other_tool, events.PY_START, None)
        monitoring.free_tool_id(other_tool)


@needs_sys_monitoring
def test_falls_back_to_global_events_beside_instruction_monitoring_tool():
    monitoring = sys.monitoring
    events = monitoring.events
    if any(
        monitoring.get_tool(tool_id) is not None
        for tool_id in range(6)
        if tool_id != SYS_MONITORING_TOOL_ID
    ):
        pytest.skip("another monitoring tool is active; event counts are not exact")
    other_tool = _free_monitoring_tool_id()
    seen = []

    def other_callback(code, offset):
        if code is format_twice.__code__:
            seen.append(offset)

    def format_twice(a):
        return f"{a}-{a!r}"

    monitoring.use_tool_id(other_tool, "test-instruction-tool")
    monitoring.register_callback(other_tool, events.INSTRUCTION, other_callback)
    monitoring.set_events(other_tool, events.INSTRUCTION)
    try:
        format_twice(1)
        events_per_call = len(seen)
        assert events_per_call > 0
        seen.clear()
        with COMPOSITE_TRACER, PushedModule(PatchingModule({examplefn: overridefn})):
            assert not COMPOSITE_TRACER.uses_local_instruction_events()
            assert examplefn(42) == 2
            assert format_twice(7) == "7-7"
            assert _local_events_for(format_twice) == 0
        assert len(seen) == events_per_call
        seen.clear()
        format_twice(1)
        assert len(seen) == events_per_call
    finally:
        monitoring.set_events(other_tool, 0)
        monitoring.register_callback(other_tool, events.INSTRUCTION, None)
        monitoring.free_tool_id(other_tool)


class Explode(ValueError):
    pass


class ExplodingModule(TracingModule):
    opcodes_wanted = frozenset(
        [
            dis.opmap.get("BINARY_ADD", 256),
            dis.opmap.get("BINARY_OP", 256),  # on >3.11
        ]
    )
    was_called = False

    def __call__(self, frame, codeobj, codenum):
        self.was_called = True
        raise Explode("I explode")


def test_tracer_propagates_errors():
    mod = ExplodingModule()
    COMPOSITE_TRACER.push_module(mod)
    try:
        with pytest.raises(Explode), COMPOSITE_TRACER:
            x, y = 1, 3
            x + y
    finally:
        COMPOSITE_TRACER.pop_config(mod)


def test_deadline_check_runs_periodically_until_it_raises():
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise Explode

    def noop(x):
        return x

    with DeadlineCheck(check):
        with pytest.raises(Explode):
            with COMPOSITE_TRACER:
                for i in range(10_000):
                    noop(i)
        with COMPOSITE_TRACER:
            for i in range(10_000):
                noop(i)
    assert calls == 3


class CountingContextManager:
    def __init__(self):
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.entered += 1

    def __exit__(self, *a):
        self.exited += 1
        return False


@pytest.mark.parametrize("padding", range(0, 130, 3))
def test_deadline_check_does_not_interrupt_cleanup(padding):
    def pad(n):
        return pad(n - 1) if n else None

    def check():
        raise Explode

    cm = CountingContextManager()
    finally_runs = 0

    def run():
        nonlocal finally_runs
        pad(padding)
        with cm:
            pad(1)
        try:
            pad(1)
        finally:
            finally_runs += 1
        for _ in range(10_000):
            pad(1)

    with DeadlineCheck(check):
        with pytest.raises(Explode):
            with COMPOSITE_TRACER:
                run()
    assert (cm.entered, cm.exited) == (1, 1)
    assert finally_runs == 1


def test_symbolic_iterators_and_counter_proxy_do_not_leak_tracing():
    import collections
    from typing import Dict, FrozenSet, List

    from crosshair import behavior_compare as bc
    from crosshair import core_and_libs  # noqa: F401
    from crosshair.util import IgnoreAttempt

    # Early-closing symbolic container iterators entered with tracing off must
    # not turn tracing on or leave it enabled after GeneratorExit.
    with COMPOSITE_TRACER, NoTracing():
        space = bc.StateSpace(1e9, search_root=bc.RootNode())
        with bc.Patched(), bc.StateSpaceContext(space):
            for typ in (List[int], Dict[int, int], FrozenSet[int]):
                sym = bc.proxy_for_type(typ, "x")
                it = iter(sym)
                try:
                    next(it)
                except StopIteration:
                    pass
                finally:
                    it.close()
                assert not is_tracing()

    # Constructing Counter / OrderedDict proxies across multiple pinning
    # attempts with tracing off must keep tracing off before and after
    # ResumedTracing exits via IgnoreAttempt (issue #831).
    args = (collections.Counter({"a": 1}), collections.Counter({"a": 2, "b": 3}))
    search_root = bc.RootNode()
    with COMPOSITE_TRACER, NoTracing():
        for _ in range(10):
            space = bc.StateSpace(1e9, search_root=search_root)
            try:
                with bc.Patched(), bc.StateSpaceContext(space):
                    assert not is_tracing()
                    proxies = {
                        n: bc.proxy_for_type(bc._proxy_type(v), n)
                        for n, v in zip(("a", "b"), args)
                    }
                    assert not is_tracing()
                    with ResumedTracing():
                        for name, value in zip(("a", "b"), args):
                            bc.pin_to(proxies[name], value)
                        bc.summarize_execution(
                            lambda a, b: a + b, [proxies["a"], proxies["b"]]
                        )
                    assert not is_tracing()
                break
            except IgnoreAttempt:
                assert not is_tracing()
            _, exhausted = space.bubble_status(None)
            if exhausted:
                break
