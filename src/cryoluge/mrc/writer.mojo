
from std.sys import size_of, Endian

from cryoluge.io import BinaryWriter, require_endian, OwnedFileWriter
from cryoluge.image import Image, Vec
from cryoluge.mrc.mode import Mode
from cryoluge.mrc.machine_stamp import MachineStamp
from cryoluge.mrc.header import MrcHeader, _endian


def mrc_size(
    mode: Mode,
    size: Vec[3,.int],
    *,
    extended_header_size: Int = 0
) -> Int:
    return MrcHeader.size
        + extended_header_size
        + mode.slice_size(size.x(), size.y())*Int(size.z())


struct Writer[
    W: BinaryWriter,
    origin: Origin[mut=True]
](Movable):
    var _writer: Pointer[Self.W, Self.origin]
    var _inner: _Inner

    def __init__(
        out self,
        ref [Self.origin] writer: Self.W
    ) raises:
        self._writer = Pointer(to=writer)
        self._inner = _Inner()
    
    def set_mode(mut self, v: Mode):
        self._inner._header.set_mode(v)

    def set_size(mut self, v: Vec[3,.int]):
        self._inner._header.set_size(v.map_dtype[.uint32]())
        # TODO: abort on uint32 overflow?

    def write_header(self) raises:
        self._inner.write_header(self._writer[])

    def write_3d_real[dtype: DType](self, mut img: Image[3,dtype]) raises:
        self._inner.write_3d_real(self._writer[], img)

    def write_2d_real[dtype: DType](self, mut img: Image[2,dtype], *, z: UInt32=0) raises:
        self._inner.write_2d_real(self._writer[], img, z)


struct OwnedWriter[
    W: BinaryWriter & Movable & Deinitable
](Movable):
    var _writer: Self.W
    var _inner: _Inner

    def __init__(
        out self,
        var writer: Self.W
    ) raises:
        self._writer = writer^
        self._inner = _Inner()
    
    def set_mode(mut self, v: Mode):
        self._inner._header.set_mode(v)

    def set_size(mut self, v: Vec[3,.int]):
        self._inner._header.set_size(v.map_dtype[.uint32]())
        # TODO: abort on uint32 overflow?

    def write_header(mut self) raises:
        self._inner.write_header(self._writer)

    def write_3d_real[dtype: DType](mut self, mut img: Image[3,dtype]) raises:
        self._inner.write_3d_real(self._writer, img)

    def write_2d_real[dtype: DType](mut self, mut img: Image[2,dtype], *, z: UInt32=0) raises:
        self._inner.write_2d_real(self._writer, img, z)


struct _Inner(Movable):

    var _header: MrcHeader

    def __init__(out self) raises:

        # the pixel write functions currently assume the native byte order matches the file byte order,
        # and we're only supporting little endian (for now),
        # so make sure the target architecture matches the code
        require_endian[_endian]()
    
        # allocate the header buffer
        self._header = MrcHeader()

        # only writing little endian files are supported for now
        self._header.set_machine_stamp(MachineStamp.LittleEndian)
        
    def write_header(self, mut writer: Some[BinaryWriter]) raises:
        writer.seek_to(0)
        writer.write_bytes(self._header.span())

    def write_3d_real[dtype: DType](self, mut writer: Some[BinaryWriter], mut img: Image[3,dtype]) raises:

        # run checks before write
        self._header.check_sizes(img.sizes())
        self._header.check_real_dtype[dtype]()

        # write the image
        writer.seek_to(self._header.pixels_offset())
        writer.write_bytes(img.span_bytes())

    def write_2d_real[dtype: DType](self, mut writer: Some[BinaryWriter], mut img: Image[2,dtype], z: UInt32) raises:

        # run checks before write
        self._header.check_sizes(img.sizes())
        self._header.check_real_dtype[dtype]()
        self._header.check_z(z)

        # write the image
        writer.seek_to(self._header.slice_offset(z))
        writer.write_bytes(img.span_bytes())
