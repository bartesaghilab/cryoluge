
from std.sys import size_of


@fieldwise_init
struct Mode(
    ImplicitlyCopyable,
    Movable,
    Equatable,
    Writable
):
    var value: UInt32
    var name: StaticString

    comptime Int8 = Self(0, "Int8")
    comptime Int16 = Self(1, "Int16")
    comptime Float32 = Self(2, "Float32")
    comptime ComplexInt16 = Self(3, "ComplexInt16")
    comptime ComplexFloat32 = Self(4, "ComplexFloat32")
    comptime UInt16 = Self(6, "UInt16")
    comptime Float16 = Self(12, "Float16")
    comptime Int4 = Self(101, "Int4")

    @staticmethod
    def unknown(value: UInt32) -> Self:
        return Self(value, "?")

    @staticmethod
    def find(value: UInt32) -> Self:
        if value == Self.Int8.value:
            return Self.Int8
        elif value == Self.Int16.value:
            return Self.Int16
        elif value == Self.Float32.value:
            return Self.Float32
        elif value == Self.ComplexInt16.value:
            return Self.ComplexInt16
        elif value == Self.ComplexFloat32.value:
            return Self.ComplexFloat32
        elif value == Self.UInt16.value:
            return Self.UInt16
        elif value == Self.Float16.value:
            return Self.Float16
        elif value == Self.Int4.value:
            return Self.Int4
        else:
            return Self.unknown(value)

    @staticmethod
    def find_real[dtype: DType]() -> Optional[Self]:
        comptime if dtype == .int8:
            return Self.Int8
        elif dtype == .int16:
            return Self.Int16
        elif dtype == .float32:
            return Self.Float32
        elif dtype == .uint16:
            return Self.UInt16
        elif dtype == .float16:
            return Self.Float16
        # TODO: how to handle int4 ?
        else:
            return None
    
    @staticmethod
    def get_real[dtype: DType]() raises -> Self:
        var mode = Self.find_real[dtype]()
        if mode is None:
            raise Error("No real mode for dtype={dtype}")
        return mode.take()

    @staticmethod
    def find_complex[dtype: DType]() -> Optional[Self]:
        comptime if dtype == .int16:
            return Self.ComplexInt16
        elif dtype == .float32:
            return Self.ComplexFloat32
        else:
            return None
    
    @staticmethod
    def get_complex[dtype: DType]() raises -> Self:
        var mode = Self.find_complex[dtype]()
        if mode is None:
            raise Error("No complex mode for dtype={dtype}")
        return mode.take()

    def slice_size(self, x: Int, y: Int) -> Int:
        if self == Self.Int8:
            return x*y*size_of[DType.int8]()
        elif self == Self.Int16:
            return x*y**size_of[DType.int16]()
        elif self == Self.Float32:
            return x*y*size_of[DType.float32]()
        elif self == Self.ComplexInt16:
            return x*y*size_of[DType.int16]()*2
        elif self == Self.ComplexFloat32:
            return x*y*size_of[DType.float32]()*2
        elif self == Self.UInt16:
            return x*y*size_of[DType.uint16]()
        elif self == Self.Float16:
            return x*y*size_of[DType.float16]()
        elif self == Self.Int4:
            return x*y/2
            # TODO: what about odd sizes?
        else:
            return 0

    def _expect_dtype[exp: DType, obs: DType](self) raises:
        if exp != obs:
            raise self.error_unexpected(exp, obs)

    def expect_dtype[dtype: DType](self) raises:
        if self == Mode.Int8:
            self._expect_dtype[.int8,dtype]()
        elif self == Self.Int16:
            self._expect_dtype[.int16,dtype]()
        elif self == Self.Float32:
            self._expect_dtype[.float32,dtype]()
        elif self == Self.ComplexInt16:
            self._expect_dtype[.int16,dtype]()
        elif self == Self.ComplexFloat32:
            self._expect_dtype[.float32,dtype]()
        elif self == Self.UInt16:
            self._expect_dtype[.uint16,dtype]()
        elif self == Self.Float16:
            self._expect_dtype[.float16,dtype]()
        elif self == Self.Int4:
            raise self.error_unsupported()
            # TODO: how to handle int4 ?

    def __eq__(self, rhs: Self) -> Bool:
        return self.value == rhs.value

    def write_to[W: Writer](self, mut writer: W):
        writer.write(self.name, "(", self.value, ")")

    def error_unknown(self) -> Error:
        return Error(t"MRC file has an unknown mode: {self.value}")

    def error_unsupported(self) -> Error:
        return Error(t"MRC file has mode {self}, which is not supported yet")

    def error_unsupported_by_func(self) -> Error:
        return Error(t"MRC file has mode {self}, which is not supported by this function: try another function")

    def error_unexpected(self, exp: DType, obs: DType) -> Error:
        return Error(t"MRC file has mode {self}, which expects DType {exp}, but {obs} was given instead")
