
from std.sys import size_of, Endian

from cryoluge.io import BinaryWriter, require_endian, OwnedFileWriter
from cryoluge.math import Vec
from cryoluge.image import Image, ComplexImage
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


struct MrcWriter[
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

    def write[dtype: DType](self, img: Image[3,dtype], *, z: Int=0) raises:
        self._inner.write(self._writer[], img, z)

    def write[dtype: DType](self, img: ComplexImage[3,dtype], *, z: Int=0) raises:
        self._inner.write(self._writer[], img, z)

    def write[dtype: DType](self, img: Image[2,dtype], *, z: Int=0) raises:
        self._inner.write(self._writer[], img, z)

    def write[dtype: DType](self, img: ComplexImage[2,dtype], *, z: Int=0) raises:
        self._inner.write(self._writer[], img, z)

    def append[dtype: DType](mut self, img: Image[3,dtype]) raises:
        self._inner.append(self._writer[], img)

    def append[dtype: DType](mut self, img: ComplexImage[3,dtype]) raises:
        self._inner.append(self._writer[], img)

    def append[dtype: DType](mut self, img: Image[2,dtype]) raises:
        self._inner.append(self._writer[], img)

    def append[dtype: DType](mut self, img: ComplexImage[2,dtype]) raises:
        self._inner.append(self._writer[], img)


struct OwnedMrcWriter[
    W: BinaryWriter & Movable & Deinitable = OwnedFileWriter
    # NOTE: need default values for all parameters here, so `open` is ergonomic
](Movable):
    var _writer: Self.W
    var _inner: _Inner

    def __init__(
        out self,
        var writer: Self.W
    ) raises:
        self._writer = writer^
        self._inner = _Inner()

    @staticmethod
    def open(path: String, *, append: Bool = False) raises -> OwnedMrcWriter[OwnedFileWriter]:
        return OwnedMrcWriter(OwnedFileWriter.open(path, append=append))

    def close(var self):
        # nothing else needed here: just deinit self
        pass
    
    def set_mode(mut self, v: Mode):
        self._inner._header.set_mode(v)

    def set_size(mut self, v: Vec[3,.int]):
        self._inner._header.set_size(v.map_dtype[.uint32]())
        # TODO: abort on uint32 overflow?

    def write_header(mut self) raises:
        self._inner.write_header(self._writer)

    def write[dtype: DType](mut self, img: Image[3,dtype], *, z: Int=0) raises:
        self._inner.write(self._writer, img, z)

    def write[dtype: DType](mut self, img: ComplexImage[3,dtype], *, z: Int=0) raises:
        self._inner.write(self._writer, img, z)

    def write[dtype: DType](mut self, img: Image[2,dtype], *, z: Int=0) raises:
        self._inner.write(self._writer, img, z)

    def write[dtype: DType](mut self, img: ComplexImage[2,dtype], *, z: Int=0) raises:
        self._inner.write(self._writer, img, z)

    def append[dtype: DType](mut self, img: Image[3,dtype]) raises:
        self._inner.append(self._writer, img)

    def append[dtype: DType](mut self, img: ComplexImage[3,dtype]) raises:
        self._inner.append(self._writer, img)

    def append[dtype: DType](mut self, img: Image[2,dtype]) raises:
        self._inner.append(self._writer, img)

    def append[dtype: DType](mut self, img: ComplexImage[2,dtype]) raises:
        self._inner.append(self._writer, img)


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

    def write[dtype: DType](self, mut writer: Some[BinaryWriter], img: Image[3,dtype], z: Int) raises:

        # run checks before write
        self._header.check_real_dtype[dtype]()
        self._header.check_sizes_2d(img.sizes().project[2]())
        var z_u32 = self._header.check_z(z, img.sizes().z())

        # write the image
        writer.seek_to(self._header.slice_offset(z_u32))
        writer.write_bytes(img.span_bytes())

    def write[dtype: DType](self, mut writer: Some[BinaryWriter], img: ComplexImage[3,dtype], z: Int) raises:

        # run checks before write
        self._header.check_complex_dtype[dtype]()
        self._header.check_sizes_2d(img.sizes().project[2]())
        var z_u32 = self._header.check_z(z, img.sizes().z())

        # write the image
        writer.seek_to(self._header.slice_offset(z_u32))
        writer.write_bytes(img.span_bytes())

    def write[dtype: DType](self, mut writer: Some[BinaryWriter], img: Image[2,dtype], z: Int) raises:

        # run checks before write
        self._header.check_real_dtype[dtype]()
        self._header.check_sizes_2d(img.sizes())
        var z_u32 = self._header.check_z(z, 1)

        # write the image
        writer.seek_to(self._header.slice_offset(z_u32))
        writer.write_bytes(img.span_bytes())

    def write[dtype: DType](self, mut writer: Some[BinaryWriter], img: ComplexImage[2,dtype], z: Int) raises:

        # run checks before write
        self._header.check_complex_dtype[dtype]()
        self._header.check_sizes_2d(img.sizes())
        var z_u32 = self._header.check_z(z, 1)

        # write the image
        writer.seek_to(self._header.slice_offset(z_u32))
        writer.write_bytes(img.span_bytes())

    def append[dtype: DType](mut self, mut writer: Some[BinaryWriter], img: Image[3,dtype]) raises:
        var z = self._header.append_mode_size(img)
        self.write(writer, img, z)

    def append[dtype: DType](mut self, mut writer: Some[BinaryWriter], img: ComplexImage[3,dtype]) raises:
        var z = self._header.append_mode_size(img)
        self.write(writer, img, z)

    def append[dtype: DType](mut self, mut writer: Some[BinaryWriter], img: Image[2,dtype]) raises:
        var z = self._header.append_mode_size(img)
        self.write(writer, img, z)

    def append[dtype: DType](mut self, mut writer: Some[BinaryWriter], img: ComplexImage[2,dtype]) raises:
        var z = self._header.append_mode_size(img)
        self.write(writer, img, z)
