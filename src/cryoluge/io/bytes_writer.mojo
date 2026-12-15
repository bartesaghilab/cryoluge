
from std.sys import size_of

from cryoluge.lang import debug_assert
from cryoluge.io import as_byte_span
from cryoluge.io.buffers import ByteBuffer
from cryoluge.io.binary_writer import BinaryWriter
from cryoluge.io.bytes_reader import BytesReader


struct BytesWriter[
    origin: MutOrigin
](BinaryWriter, Movable):
    """
    Writes bytes to a buffer held by reference.
    """

    var buf: Span[Byte, Self.origin]
    var _inner: _Inner

    def __init__(out self, buf: Span[Byte,Self.origin], pos: Int = 0):
        self.buf = buf
        self._inner = _Inner(pos)

    def bytes_written(self) -> Int:
        return self._inner.bytes_written()

    def bytes_remaining(self) -> Int:
        return self._inner.bytes_remaining(self.buf)
        
    def span_written(self) -> Span[Byte,Self.origin]:
        return self._inner.span_written(self.buf)

    def reset(mut self):
        self._inner.reset()

    def write_bytes(mut self, bytes: Span[Byte,_]) raises:
        self._inner.write_bytes(self.buf, bytes)

    def write_from_reader(mut self, mut src: BytesReader, length: Int) raises:
        self._inner.write_from_reader(self.buf, src, length)

    def skip_bytes(mut self, size: Int) raises:
        self._inner.skip_bytes(self.buf, size)

    def offset(self) -> Int:
        return self._inner.offset()

    def seek_to(mut self, offset: Int) raises:
        self._inner.seek_to(self.buf, offset)

    def seek_by(mut self, offset: Int) raises:
        self._inner.seek_by(self.buf, offset)


struct OwnedBytesWriter(BinaryWriter, Movable):
    """
    Writes bytes to a buffer given by value.
    """

    var _buf: ByteBuffer
    var _inner: _Inner

    def __init__(out self, var buf: ByteBuffer, pos: Int = 0):
        self._buf = buf^
        self._inner = _Inner(pos)

    def bytes_written(self) -> Int:
        return self._inner.bytes_written()

    def bytes_remaining(self) -> Int:
        return self._inner.bytes_remaining(self._buf.span())
        
    def span_written(self) -> Span[Byte,origin_of(self._buf)]:
        return self._inner.span_written(self._buf.span())

    def reset(mut self):
        self._inner.reset()

    def write_bytes(mut self, bytes: Span[Byte,_]) raises:
        self._inner.write_bytes(self._buf.span(), bytes)

    def write_from_reader(mut self, mut src: BytesReader, length: Int) raises:
        self._inner.write_from_reader(self._buf.span(), src, length)

    def skip_bytes(mut self, size: Int) raises:
        self._inner.skip_bytes(self._buf.span(), size)

    def offset(self) -> Int:
        return self._inner.offset()

    def seek_to(mut self, offset: Int) raises:
        self._inner.seek_to(self._buf.span(), offset)

    def seek_by(mut self, offset: Int) raises:
        self._inner.seek_by(self._buf.span(), offset)


struct _Inner(Movable):
    """
    Self-referential structs are a huge pain in lifetime/origin-tracking languages.
    This version of `BytesWriter` works without storing the buffer reference as a struct member.
    """

    var _pos: Int

    @inline(.always)
    def __init__(out self, pos: Int = 0):
        self._pos = pos

    @inline(.always)
    def bytes_written(self) -> Int:
        return self._pos

    @inline(.always)
    def capacity(self, buf: Span[Byte,_]) -> Int:
        var capacity = len(buf)
        debug_assert(
            self._pos <= capacity,
            "pos overflowed the buffer (pos=", self._pos, ", capacity=", capacity, ")"
        )
        return capacity

    @inline(.always)
    def bytes_remaining(self, buf: Span[Byte,_]) -> Int:
        return self.capacity(buf) - self._pos
        
    @inline(.always)
    def span_written[origin: Origin](self, buf: Span[Byte,origin]) -> Span[Byte,origin]:
        _ = self.capacity(buf)
        return buf.unsafe_subspan(offset=0, length=self._pos)

    @inline(.always)
    def reset(mut self):
        self._pos = 0

    def write_bytes[origin: MutOrigin](mut self, buf: Span[Byte,origin], bytes: Span[Byte,_]) raises:
        var size = len(bytes)
        var bytes_remaining = self.bytes_remaining(buf)
        debug_assert(
            size <= bytes_remaining,
            "Buffer overflow: write=", size, ", remaining=", bytes_remaining
        )
        buf.unsafe_subspan(offset=self._pos, length=size)
            .copy_from(bytes)
        self._pos += size

    def write_from_reader[origin: MutOrigin](mut self, buf: Span[Byte,origin], mut src: BytesReader, length: Int) raises:
        self.write_bytes(buf, src.span_remaining(length=length))
        src.skip_bytes(length)

    @inline(.always)
    def skip_bytes[origin: MutOrigin](mut self, buf: Span[Byte,origin], size: Int) raises:
        if size > self.bytes_remaining(buf):
            raise Error(String("Buffer underflow: skip=", size, ", remaining=", self.bytes_remaining(buf)))
        self._pos += size

    @inline(.always)
    def offset(self) -> Int:
        return self._pos

    @inline(.always)
    def seek_to(mut self, buf: Span[Byte,_], offset: Int) raises:
        if offset > self.capacity(buf):
            raise Error(String("Seek overflow: seek=", offset, ", capacity=", self.capacity(buf)))
        self._pos = offset

    @inline(.always)
    def seek_by(mut self, buf: Span[Byte,_], offset: Int) raises:
        var pos = self._pos + offset
        if pos < 0 or pos > self.capacity(buf):
            raise Error(String("Seek overflow: offset_before=", self._pos, ", seek=", offset, ", offset_after=", pos))
        self._pos = pos
