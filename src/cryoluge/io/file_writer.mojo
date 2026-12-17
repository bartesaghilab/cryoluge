
from std.io import RawFileDescriptor
from std.os import SEEK_CUR, SEEK_SET
from std.ffi import c_int

from cryoluge.lang import abort
from cryoluge.io.buffers import ByteBuffer
from cryoluge.io.binary_writer import BinaryWriter
from cryoluge.io.bytes_writer import OwnedBytesWriter
from cryoluge.io.bytes_reader import BytesReader


comptime DEFAULT_BUF_SIZE = 16*1024


struct FileWriter[origin: Origin](
    Movable,
    BinaryWriter
):
    var _fh: Pointer[FileHandle,Self.origin]
    var _inner: _Inner

    def __init__(out self, ref [Self.origin] fh: FileHandle, *, buf_size: Int = DEFAULT_BUF_SIZE):
        self._fh = Pointer(to=fh)
        self._inner = _Inner(fh, buf_size=buf_size)

    def write_bytes(mut self, bytes: Span[Byte,_]) raises:
        self._inner.write_bytes(bytes)

    def flush(mut self) raises:
        self._inner.flush()

    def skip_bytes(mut self, size: Int) raises:
        self._inner.skip_bytes(self._fh[], size)

    def offset(self) -> Int:
        return self._inner.offset()

    def seek_to(mut self, offset: Int) raises:
        self._inner.seek_to(self._fh[], offset)

    def seek_by(mut self, offset: Int) raises:
        self._inner.seek_by(self._fh[], offset)


struct OwnedFileWriter(
    Movable,
    BinaryWriter
):
    var _fh: FileHandle
    var _inner: _Inner

    @staticmethod
    def open(path: String, *, append: Bool = False) raises -> Self:
        var mode = 'a' if append else 'w'
        return Self(open(path, mode))

    def __init__(out self, var fh: FileHandle, *, buf_size: Int = DEFAULT_BUF_SIZE):
        self._fh = fh^
        self._inner = _Inner(self._fh, buf_size=buf_size)

    def __deinit__(deinit self):

        # need to explicitly control deinit order:
        # close the inner before the file handle
        _ = self._inner
        _ = self._fh

    def close(var self):
        # nothing else needed here: just deinit self
        pass

    def write_bytes(mut self, bytes: Span[Byte,_]) raises:
        self._inner.write_bytes(bytes)

    def flush(mut self) raises:
        self._inner.flush()

    def skip_bytes(mut self, size: Int) raises:
        self._inner.skip_bytes(self._fh, size)

    def offset(self) -> Int:
        return self._inner.offset()

    def seek_to(mut self, offset: Int) raises:
        self._inner.seek_to(self._fh, offset)

    def seek_by(mut self, offset: Int) raises:
        self._inner.seek_by(self._fh, offset)


@fieldwise_init
struct _Inner(Movable):
    var _fd: RawFileDescriptor
    var _buf: OwnedBytesWriter
    var _offset: Int  # write pos, from start of file

    def __init__(out self, fh: FileHandle, *, buf_size: Int = 16*1024):
        self._fd = RawFileDescriptor(c_int(fh.handle))
        self._buf = OwnedBytesWriter(ByteBuffer(buf_size))
        self._offset = 0

    def __deinit__(deinit self):
        # flush any remaining buffers
        try:
            self.flush()
        except:
            abort(
                "failed to flush FileWriter buffer in __deinit__, but can't raise errors here."
                " Try calling flush() before __deinit__ to handle this error."
            )

    def write_bytes(mut self, bytes: Span[Byte,_]) raises:

        var reader = BytesReader(bytes)

        while True:

            if reader.bytes_remaining() <= 0:
                break

            # write whatever will fit into the buffer
            var size = min(reader.bytes_remaining(), self._buf.bytes_remaining())
            try:
                self._buf.write_from_reader(reader, size)
            except:
                pass  # reading from a byte buffer within its bounds *should be* infallible
            self._offset += size

            # flush the buffer, if needed
            if self._buf.bytes_remaining() == 0:
                self.flush()

    def flush(mut self) raises:

        if len(self._buf.span_written()) <= 0:
            return

        self._fd.write_bytes(self._buf.span_written())
        # amazingly, a file write operation doesn't raise, or return an error code
        # but we should make this function signature have raises anyway, because that's probably a bug in the stdlib
        self._buf.reset()

    def skip_bytes(mut self, fh: FileHandle, size: Int) raises:
        self.flush()
        self.seek_by(fh, size)

    def offset(self) -> Int:
        return self._offset

    def seek_to(mut self, fh: FileHandle, offset: Int) raises:

        # short circuit if we're not really moving
        if offset == self._offset:
            return

        self.flush()

        # seek the file
        _ = fh.seek(offset, SEEK_SET)
        self._offset = offset

    def seek_by(mut self, fh: FileHandle, offset: Int) raises:

        # short circuit if we're not really moving
        if offset == 0:
            return

        var new_offset = self._offset + offset
        if new_offset < 0:
            raise Error(String("Seek underflow: offset_before=", self._offset, ", seek=", offset, ", offset_after=", new_offset))

        self.flush()

        # seek the file
        _ = fh.seek(offset, SEEK_CUR)
        self._offset = new_offset
