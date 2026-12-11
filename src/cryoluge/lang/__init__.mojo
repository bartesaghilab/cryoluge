
from .lexical_scope import *
from .intcast import *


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
