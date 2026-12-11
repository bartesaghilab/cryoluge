
from cryoluge.lang import abort


struct DictAccessor[
    K: KeyElement & Copyable & Deinitable,
    V: Movable & Deinitable,
    origin: Origin
](
    Movable
):
    var _dict: Pointer[Dict[Self.K,Self.V],Self.origin]
    var _key: Self.K

    @inline(.always)
    def __init__(out self, ref [Self.origin] dict: Dict[Self.K,Self.V], var key: Self.K):
        self._dict = Pointer(to=dict)
        self._key = key^

    @inline(.always)
    def exists(self) -> Bool:
        ref dict = self._dict[]
        return self._key in dict

    @inline(.always)
    def get(self) -> Optional[Pointer[Self.V,origin_of(self._dict[][self._key])]]:
        ref dict = self._dict[]
        try:
            return Pointer(to=dict[self._key])
        except KeyError:
            return None

    def _abort(self, *, msg: Optional[String] = None) -> Never:
        if msg is not None:
            comptime if conforms_to(Self.K, Writable):
                abort(t"{msg.value()}: key={self._key}")
            else:
                abort(msg.value())
        else:
            comptime if conforms_to(Self.K, Writable):
                abort(t"dict has no key: {self._key}")
            else:
                abort("key not in dict")

    @inline(.always)
    def get_or_abort(self, *, msg: Optional[String] = None) -> ref [origin_of(self._dict[][self._key])] Self.V:
        ref dict = self._dict[]
        try:
            return dict[self._key]
        except KeyError:
            self._abort(msg=msg)

    # The Mojo compiler isn't smart enough to figure out when the dict reference is mutable,
    # (or I can't figure out how to express that in the code ...),
    # so help it along with some unsafe casts
    @inline(.always)
    def _dict_mut(self) -> ref [Self.origin.unsafe_mut_cast[True]()] Dict[Self.K,Self.V]
        where Self.origin.mut:

        return self._dict.unsafe_mut_cast[True]()[]

    @inline(.always)
    def set(self, var v: Self.V)
        where Self.origin.mut:

        ref dict = self._dict_mut()
        dict[self._key.copy()] = v^

    @inline(.always)
    def set_get(self, var v: Self.V) -> ref [origin_of(self._dict[][self._key])] Self.V
        where Self.origin.mut:

        ref dict = self._dict_mut()
        dict[self._key.copy()] = v^
        try:
            return dict[self._key]
        except KeyError:
            abort("dict still doesn't have value, even right after setting it")

    @inline(.always)
    def remove(self)
        where Self.origin.mut:

        _ = self.take()

    @inline(.always)
    def take(self) -> Optional[Self.V]
        where Self.origin.mut:

        ref dict = self._dict_mut()
        try:
            return dict.pop(self._key)
        except KeyError:
            return None

    @inline(.always)
    def take_or_abort(self, *, msg: Optional[String] = None) -> Self.V
        where Self.origin.mut:

        var _v = self.take()
        if _v is None:
            self._abort(msg=msg)

        return _v.take()
