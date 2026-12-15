
from cryoluge.io import as_byte_span
from cryoluge.io.endian import Endian, swap_bytes_if_needed


trait BinaryWriter:
    def write_bytes(mut self, bytes: Span[Byte,_]) raises: ...

    def skip_bytes(mut self, size: Int) raises: ...
    def offset(self) -> Int: ...
    def seek_to(mut self, offset: Int) raises: ...
    def seek_by(mut self, offset: Int) raises: ...

    def write_scalar[dtype: DType](mut self, v: Scalar[dtype]) raises:
        self.write_bytes(as_byte_span(v))

    def write_scalar[dtype: DType, endian: Endian](mut self, var v: Scalar[dtype]) raises:
        swap_bytes_if_needed[dtype, endian](v)
        self.write_scalar(v)

    def write_u8(mut self, var v: UInt8) raises:
        self.write_scalar[DType.uint8](v)

    def write_i8(mut self, var v: Int8) raises:
        self.write_scalar[DType.int8](v)

    def write_u16[endian: Endian](mut self, var v: UInt16) raises:
        self.write_scalar[DType.uint16, endian](v)

    def write_i16[endian: Endian](mut self, var v: Int16) raises:
        self.write_scalar[DType.int16, endian](v)

    def write_u32[endian: Endian](mut self, var v: UInt32) raises:
        self.write_scalar[DType.uint32, endian](v)

    def write_i32[endian: Endian](mut self, var v: Int32) raises:
        self.write_scalar[DType.int32, endian](v)

    def write_u64[endian: Endian](mut self, var v: UInt64) raises:
        self.write_scalar[DType.uint64, endian](v)

    def write_i64[endian: Endian](mut self, var v: Int64) raises:
        self.write_scalar[DType.int64, endian](v)

    def write_f32[endian: Endian](mut self, var v: Float32) raises:
        self.write_scalar[DType.float32, endian](v)

    def write_f64[endian: Endian](mut self, var v: Float64) raises:
        self.write_scalar[DType.float64, endian](v)

    def write_string(mut self, var v: StringSpan) raises:
        self.write_bytes(v.as_bytes())

    # TODO: boolean?
    # TODO: arrays?
