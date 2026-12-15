
from cryoluge.io.buffers import DynamicByteBuffer
from cryoluge.io.binary_writer import BinaryWriter
from cryoluge.io.bytes_reader import BytesReader


struct DynamicBufferWriter[
    origin: MutOrigin
](BinaryWriter, Movable):
    """
    Writes bytes to a dynamic buffer held by reference.
    """

    var buf: Pointer[DynamicByteBuffer,Self.origin]
    var _inner: _Inner

    def __init__(out self, ref [Self.origin] buf: DynamicByteBuffer, pos: Int = 0):
        self.buf = Pointer(to=buf)
        self._inner = _Inner(pos)

    def bytes_written(self) -> Int:
        return self._inner.bytes_written()

    def span_written(self) -> Span[Byte,origin_of(self.buf[]._buf)]:
        return self._inner.span_written(self.buf[])

    def reset(mut self):
        self._inner.reset()

    def write_bytes(mut self, bytes: Span[Byte,_]) raises:
        self._inner.write_bytes(self.buf[], bytes)

    def write_from_reader(mut self, mut src: BytesReader, length: Int) raises:
        self._inner.write_from_reader(self.buf[], src, length)

    def skip_bytes(mut self, size: Int) raises:
        self._inner.skip_bytes(self.buf[], size)

    def offset(self) -> Int:
        return self._inner.offset()

    def seek_to(mut self, offset: Int) raises:
        self._inner.seek_to(self.buf[], offset)

    def seek_by(mut self, offset: Int) raises:
        self._inner.seek_by(self.buf[], offset)


struct OwnedDynamicBufferWriter(BinaryWriter, Movable):
    """
    Writes bytes to a dynamic buffer given by value.
    """

    var _buf: DynamicByteBuffer
    var _inner: _Inner

    def __init__(out self, var buf: DynamicByteBuffer, pos: Int = 0):
        self._buf = buf^
        self._inner = _Inner(pos)

    def bytes_written(self) -> Int:
        return self._inner.bytes_written()

    def span_written(self) -> Span[Byte,origin_of(self._buf._buf)]:
        return self._inner.span_written(self._buf)

    def reset(mut self):
        self._inner.reset()

    def write_bytes(mut self, bytes: Span[Byte,_]) raises:
        self._inner.write_bytes(self._buf, bytes)

    def write_from_reader(mut self, mut src: BytesReader, length: Int) raises:
        self._inner.write_from_reader(self._buf, src, length)

    def skip_bytes(mut self, size: Int) raises:
        self._inner.skip_bytes(self._buf, size)

    def offset(self) -> Int:
        return self._inner.offset()

    def seek_to(mut self, offset: Int) raises:
        self._inner.seek_to(self._buf, offset)

    def seek_by(mut self, offset: Int) raises:
        self._inner.seek_by(self._buf, offset)


struct _Inner(Movable):
    """
    Self-referential structs are a huge pain in lifetime/origin-tracking languages.
    This version of `DynamicBufferWriter` works without storing the buffer reference as a struct member.
    """

    var _pos: Int

    @inline(.always)
    def __init__(out self, pos: Int = 0):
        self._pos = pos

    @inline(.always)
    def bytes_written(self) -> Int:
        return self._pos

    @inline(.always)
    def span_written(self, ref buf: DynamicByteBuffer) -> Span[Byte,origin_of(buf._buf)]:
        return buf.span(start=0, length=self._pos)

    @inline(.always)
    def bytes_remaining(self, buf: DynamicByteBuffer) -> Int:
        return buf.length() - self._pos
        
    @inline(.always)
    def reset(mut self):
        self._pos = 0

    def write_bytes(mut self, mut buf: DynamicByteBuffer, bytes: Span[Byte,_]) raises:

        var size = len(bytes)

        # allocate more space, if needed
        var bytes_remaining = self.bytes_remaining(buf)
        if size > bytes_remaining:
            buf.ensure(self._pos + size)

        buf.span(start=self._pos, length=size)
            .copy_from(bytes)
        self._pos += size

    def write_from_reader(mut self, mut buf: DynamicByteBuffer, mut src: BytesReader, length: Int) raises:
        self.write_bytes(buf, src.span_remaining(length=length))
        src.skip_bytes(length)

    @inline(.always)
    def skip_bytes(mut self, buf: DynamicByteBuffer, size: Int) raises:
        self._pos += size

    @inline(.always)
    def offset(self) -> Int:
        return self._pos

    @inline(.always)
    def seek_to(mut self, buf: DynamicByteBuffer, offset: Int) raises:
        self._pos = offset

    @inline(.always)
    def seek_by(mut self, mut buf: DynamicByteBuffer, offset: Int) raises:
        self._pos += offset
