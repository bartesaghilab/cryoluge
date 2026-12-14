
from .lexical_scope import *
from .intcast import *


from std.reflection import SourceLocation, call_location
from std.builtin.debug_assert import _assert_enabled, _debug_assert_fail
from std.sys.intrinsics import assume


@inline(.always)
def get_stack_trace() -> Optional[String]:
    try:
        raise Error()
    except e:
        return e.get_stack_trace()


@inline(.always)
def print_stack_trace():
    var stack_trace = get_stack_trace()
    if stack_trace:
        print(stack_trace.value())
    else:
        print("(No stack trace available)")


@inline(.always)
def abort(msg: String) -> Never:
    print_stack_trace()
    std.os.abort(msg)


@inline(.always)
def abort(msg: std.format.tstring.TString) -> Never:
    print_stack_trace()
    std.os.abort(msg)


@inline(.always)
def debug_assert[
    assert_mode: StaticString = "none",
    *Ts: Writable,
    cpu_only: Bool = False,
    _use_compiler_assume: Bool = False
](
    cond: Bool,
    *messages: *Ts,
    location: Optional[SourceLocation] = None
):

    comptime if _assert_enabled[assert_mode, cpu_only]():
        if cond:
            return

        print_stack_trace()

        _debug_assert_fail(
            *messages, location=location.or_else(call_location())
        )

    elif _use_compiler_assume:
        assume(cond)
