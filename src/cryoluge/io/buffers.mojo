
from std.bit import next_power_of_two
from std.memory.alloc import unsafe_alloc

from cryoluge.lang import debug_assert


struct ByteBuffer(Movable, Copyable):
    var _p: Pointer[Byte,MutUntrackedOrigin]
    var _size: Int
    var _alignment: Optional[Int]

    def __init__(
        out self,
        size: Int,
        *,
        alignment: Optional[Int] = None
    ):
        debug_assert(size >= 0, "Size can't be negative: ", size)

        # NOTE: the new Layout system removed support for runtime alignments =(
        #       so go back to unsafe_alloc() for now
        self._size = size
        self._alignment = alignment
        if alignment is None:
            self._p = unsafe_alloc[Byte](size)
        else:
            self._p = unsafe_alloc[Byte](size, alignment=alignment.value())
    
    def __deinit__(deinit self):
        self._p.unsafe_free()

    def __init__(out self, *, copy: Self):
        self = Self(copy._size, alignment=copy._alignment)
        self.span().copy_from(copy.span())

    @inline(.always)
    def length(self) -> Int:
        return self._size

    @inline(.always)
    def alignment(self) -> Optional[Int]:
        return self._alignment

    @inline(.always)
    def unsafe_ptr[origin: Origin](ref[origin] self) -> Pointer[Byte,origin]:
        return self._p
            .unsafe_mut_cast[origin.mut]()
            .unsafe_origin_cast[origin]()

    @inline(.always)
    def _check_index(self, i: Int):
        debug_assert(
            i >= 0 and i < self.length(),
            "Invalid index ", i, ":,  length=", self.length()
        )

    @inline(.always)
    def __getitem__(self, i: Int, out b: Byte):
        self._check_index(i)
        b = self.unsafe_ptr()[unsafe_offset=i]

    @inline(.always)
    def __setitem__(mut self, i: Int, b: Byte):
        self._check_index(i)
        self.unsafe_ptr()[unsafe_offset=i] = b

    @inline(.always)
    def span[origin: Origin](
        ref[origin] self,
        *,
        start: Int = 0,
        length: Optional[Int] = None
    ) -> Span[Byte,origin]:

        var span_len = length.or_else(self.length() - start)

        # safety first
        debug_assert(
            start >= 0 and span_len >= 0 and start + span_len <= self.length(),
            "Invalid span: start=", start, ", length=", span_len, ", buf length=", self.length()
        )

        return Span[Byte](unsafe_ptr=self.unsafe_ptr(), length=self._size)
            .unsafe_subspan(
                offset=start,
                length=span_len
            )

    def fill(mut self, v: Byte):
        self.span().fill(v)


struct DynamicByteBuffer(Movable, Copyable):
    var _buf: ByteBuffer

    def __init__(
        out self,
        *,
        size: Int = 64,
        alignment: Optional[Int] = None
    ):
        self._buf = ByteBuffer(size, alignment=alignment)
    
    def __init__(out self, *, copy: Self):
        self = Self(size=copy.length(), alignment=copy.alignment())
        self.span().copy_from(copy.span())

    @inline(.always)
    def length(self) -> Int:
        return self._buf.length()

    @inline(.always)
    def alignment(self) -> Optional[Int]:
        return self._buf.alignment()

    @inline(.always)
    def unsafe_ptr(ref self) -> Pointer[Byte,origin_of(self._buf)]:
        return self._buf.unsafe_ptr()

    @inline(.always)
    def __getitem__(self, i: Int, out b: Byte):
        b = self._buf[i]

    @inline(.always)
    def __setitem__(mut self, i: Int, b: Byte):
        self._buf[i] = b

    @inline(.always)
    def span(
        ref self,
        *,
        start: Int = 0,
        length: Optional[Int] = None
    ) -> Span[Byte,origin_of(self._buf)]:
        return self._buf.span(start=start, length=length)

    def fill(mut self, v: Byte):
        self._buf.fill(v)

    def expand(mut self, extra: Int):
        """WARNING: This will invalidate any outstanding (unsafe) pointers, if it reallocates!"""

        if extra <= 0:
            return

        # allocate a new buffer that's bigger than the last
        var new_buf = ByteBuffer(self.length() + extra)

        # copy the old buffer over
        new_buf.span(length=self.length()).copy_from(self._buf.span())

        self._buf = new_buf^

    def ensure(mut self, new_length: Int):
        """WARNING: This will invalidate any outstanding (unsafe) pointers, if it reallocates!"""

        if new_length <= self.length():
            return

        # pick a size that's at least the new length
        self.expand(next_power_of_two(new_length) - self.length())
