
from std.sys import size_of, Endian

from cryoluge.io import BinaryReader, require_endian, OwnedFileReader
from cryoluge.image import Image, Vec
from cryoluge.mrc.mode import Mode
from cryoluge.mrc.machine_stamp import MachineStamp
from cryoluge.mrc.header import MrcHeader, _endian


struct Reader[
    R: BinaryReader,
    origin: Origin[mut=True]
](Movable):
    var _reader: Pointer[Self.R, Self.origin]
    var _inner: _Inner

    def __init__(
        out self,
        ref [Self.origin] reader: Self.R
    ) raises:
        self._reader = Pointer(to=reader)
        self._inner = _Inner(self._reader[])

    def mode(self) raises -> Mode:
        return self._inner.mode()

    def size(self) raises -> Vec[3,.int]:
        return self._inner.size()

    def read_3d_real[dtype: DType](self, mut img: Image[3,dtype]) raises:
        return self._inner.read_3d_real(self._reader[], img)

    def read_2d_real[dtype: DType](self, mut img: Image[2,dtype], *, z: UInt32=0) raises:
        return self._inner.read_2d_real(self._reader[], img, z=z)

    # TODO: other supported dtypes


struct OwnedReader[
    R: BinaryReader & Movable & Deinitable
](Movable):
    var _reader: Self.R
    var _inner: _Inner

    def __init__(
        out self,
        var reader: Self.R
    ) raises:
        self._reader = reader^
        self._inner = _Inner(self._reader)

    @staticmethod
    def open(path: String, out reader: OwnedReader[OwnedFileReader]) raises:
        reader = OwnedReader(OwnedFileReader(path))

    def mode(self) raises -> Mode:
        return self._inner.mode()

    def size(self) raises -> Vec[3,.int]:
        return self._inner.size()

    def read_3d_real[dtype: DType](mut self, mut img: Image[3,dtype]) raises:
        return self._inner.read_3d_real(self._reader, img)

    def read_2d_real[dtype: DType](mut self, mut img: Image[2,dtype], *, z: UInt32=0) raises:
        return self._inner.read_2d_real(self._reader, img, z=z)


struct _Inner(Movable):

    var _header: MrcHeader

    def __init__(out self, mut reader: Some[BinaryReader]) raises:

        # the pixel read functions currently assume the native byte order matches the file byte order,
        # and we're only supporting little endian (for now),
        # so make sure the target architecture matches the code
        require_endian[_endian]()

        # read the MRC header into a buffer
        self._header = MrcHeader()
        reader.read_bytes_exact(self._header.span())

        # make sure the file endianess matches the machine endianess
        var endian = self._header.get_machine_stamp().endian()
        if endian != _endian:
            raise Error("Reader supports only endian ", _endian, ", but file has endian ", endian)

    def mode(self) raises -> Mode:
        return self._header.get_mode()

    def size(self) raises -> Vec[3,.int]:
        return self._header.get_size().map_dtype[.int]()

    def read_3d_real[dtype: DType](self, mut reader: Some[BinaryReader], mut img: Image[3,dtype]) raises:

        # run checks before reading
        self._header.check_sizes(img.sizes())
        self._header.check_real_dtype[dtype]()

        # read the image
        reader.seek_to(self._header.pixels_offset())
        reader.read_bytes_exact(img.span_bytes())

    # TODO: read_3d_complex

    def read_2d_real[dtype: DType](self, mut reader: Some[BinaryReader], mut img: Image[2,dtype], *, z: UInt32) raises:

        # run checks before reading
        self._header.check_sizes(img.sizes())
        self._header.check_real_dtype[dtype]()
        self._header.check_z(z)

        # read the image
        reader.seek_to(self._header.slice_offset(z))
        reader.read_bytes_exact(img.span_bytes())

    # TODO: read_2d_complex
