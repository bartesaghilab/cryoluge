
from cryoluge.lang import abort
from cryoluge.io import ByteBuffer, BytesReader, BytesWriter, Endian
from cryoluge.math import Vec
from cryoluge.mrc.mode import Mode
from cryoluge.mrc.machine_stamp import MachineStamp


# only support little endian MRC files, for now
comptime _endian = Endian.little


struct MrcHeader(
    Copyable,
    Movable
):
    var _buf: ByteBuffer

    comptime size = 1024

    def __init__(out self):
        self._buf = ByteBuffer(Self.size)
        self._buf.fill(0)

    def span(ref self) -> Span[Byte,origin_of(self._buf)]:
        return self._buf.span()

    def _reader(self, word_index: Int) -> BytesReader[origin_of(self._buf)]:
        return BytesReader(self.span(), pos=_word_offset(word_index))

    def _writer(mut self, word_index: Int) -> BytesWriter[origin_of(self._buf)]:
        return BytesWriter(self.span(), pos=_word_offset(word_index))

    def get_machine_stamp(self) -> MachineStamp:
        var r = self._reader(54)
        try:
            return MachineStamp(r.read_u8(), r.read_u8())
        except:
            _abort_header_oor()

    def set_machine_stamp(mut self, v: MachineStamp):
        var w = self._writer(54)
        try:
            w.write_u8(v._b0)
            w.write_u8(v._b1)
        except:
            _abort_header_oor()

    def get_mode(self) -> Mode:
        var r = self._reader(4)
        try:
            var mode_value = r.read_u32[_endian]()
            return Mode.find(mode_value)
        except:
            _abort_header_oor()

    def set_mode(mut self, v: Mode):
        var w = self._writer(4)
        try:
            w.write_u32[_endian](v.value)
        except:
            _abort_header_oor()

    def get_size(self) -> Vec[3,.uint32]:
        var r = self._reader(1)
        try:
            return Vec[3](
                x=r.read_u32[_endian](),
                y=r.read_u32[_endian](),
                z=r.read_u32[_endian]()
            )
        except:
            _abort_header_oor()

    def set_size(mut self, v: Vec[3,.uint32]):
        var w = self._writer(1)
        try:
            w.write_u32[_endian](v.x())
            w.write_u32[_endian](v.y())
            w.write_u32[_endian](v.z())
        except:
            _abort_header_oor()

    def get_extended_header_size(self) -> UInt32:
        try:
            var r = BytesReader(self.span(), pos=_word_offset(24))
            return r.read_u32[_endian]()
        except:
            _abort_header_oor()

    def pixels_offset(self) -> Int:
        return self._buf.length() + Int(self.get_extended_header_size())

    def slice_offset(self, z: UInt32) -> Int:
        var size = self.get_size()
        var mode = self.get_mode()
        return self.pixels_offset() + mode.slice_size(Int(size.x()), Int(size.y()))*Int(z)

    def check_sizes[dim: Int](self, img_sizes: Vec[dim,.int]) raises:
        var size = self.get_size().project[dim]().map_dtype[.int]()
        if img_sizes != size:
            raise Error(t"Destination image should have size {size}, but instead it has size {img_sizes}")

    def check_real_dtype[dtype: DType](self) raises:
        var mode = self.get_mode()
        if mode == Mode.Int8:
            mode.expect_dtype[dtype]()
        elif mode == Mode.Int16:
            mode.expect_dtype[dtype]()
        elif mode == Mode.Float32:
            mode.expect_dtype[dtype]()
        elif mode == Mode.UInt16:
            mode.expect_dtype[dtype]()
        elif mode == Mode.Float16:
            mode.expect_dtype[dtype]()
        elif mode == Mode.Int4:
            mode.expect_dtype[dtype]()
        else:
            raise mode.error_unsupported()

    # TODO: check_complex_dtype

    def check_z(self, z: UInt32) raises:
        var sz = self.get_size().z()
        if z >= sz:
            raise Error(t"z={z} is out of range [0,{sz})")


def _word_offset(word_number: Int) -> Int:
    # words are numbered starting at 1 (sigh) and have 4 bytes each
    return (word_number - 1)*4


def _abort_header_oor() -> Never:
    # this shouldn't be possible, unless there's a bug in the header read/write code
    abort("MRC header out-of-range")
