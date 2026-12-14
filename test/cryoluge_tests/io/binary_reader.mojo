
from std.sys import Endian
from std.testing import assert_equal, assert_raises

from cryoluge.lang import debug_assert
from cryoluge.io import ByteBuffer, BytesReader, Endian
from cryoluge.test import assert_equal_buffers

from cryoluge_testlib import ModuleTests, TestLocation
comptime tests = ModuleTests(__functions_in_module(), lambda () -> TestLocation: TestLocation())


def test_read_scalars() raises:

    var buf = ByteBuffer(8)
    var reader = BytesReader(buf.span())

    # 1-byte integers
    write_buf(buf, 5)
    assert_equal(reader.read_u8(), UInt8(5))
    reader.reset()
    write_buf(buf, 251)
    assert_equal(reader.read_i8(), Int8(-5))

    reader.reset()

    # 2-byte integers
    write_buf(buf, 1, 2)
    assert_equal(reader.read_u16[.little](), UInt16(513))
    reader.reset()
    write_buf(buf, 2, 1)
    assert_equal(reader.read_u16[.big](), UInt16(513))
    reader.reset()
    write_buf(buf, 255, 253)
    assert_equal(reader.read_i16[.little](), Int16(-513))
    reader.reset()
    write_buf(buf, 253, 255)
    assert_equal(reader.read_i16[.big](), Int16(-513))

    reader.reset()

    # 4-byte integers
    write_buf(buf, 1, 2, 3, 4)
    assert_equal(reader.read_u32[.little](), UInt32(67305985))
    reader.reset()
    write_buf(buf, 4, 3, 2, 1)
    assert_equal(reader.read_u32[.big](), UInt32(67305985))
    reader.reset()
    write_buf(buf, 255, 253, 252, 251)
    assert_equal(reader.read_i32[.little](), Int32(-67305985))
    reader.reset()
    write_buf(buf, 251, 252, 253, 255)
    assert_equal(reader.read_i32[.big](), Int32(-67305985))

    reader.reset()

    # 8-byte integers
    write_buf(buf, 1, 2, 3, 4, 5, 6, 7, 8)
    assert_equal(reader.read_u64[.little](), UInt64(578437695752307201))
    reader.reset()
    write_buf(buf, 8, 7, 6, 5, 4, 3, 2, 1)
    assert_equal(reader.read_u64[.big](), UInt64(578437695752307201))
    reader.reset()
    write_buf(buf, 255, 253, 252, 251, 250, 249, 248, 247)
    assert_equal(reader.read_i64[.little](), Int64(-578437695752307201))
    reader.reset()
    write_buf(buf, 247, 248, 249, 250, 251, 252, 253, 255)
    assert_equal(reader.read_i64[.big](), Int64(-578437695752307201))

    reader.reset()

    # 4-byte floats
    write_buf(buf, 0b10110000, 0b11000001, 0b01001110, 0b01001100)
    assert_equal(reader.read_f32[.little](), Float32(5.42e7))
    reader.reset()
    write_buf(buf, 0b01001100, 0b01001110, 0b11000001, 0b10110000)
    assert_equal(reader.read_f32[.big](), Float32(5.42e7))

    reader.reset()

    # 8-byte floats
    write_buf(buf,
        0b01011000, 0b11111010, 0b01001000, 0b00110001,
        0b00101010, 0b11101110, 0b01000101, 0b01000011
    )
    assert_equal(reader.read_f64[.little](), Float64(1.2345678987654321e16))
    reader.reset()
    write_buf(buf,
        0b01000011, 0b01000101, 0b11101110, 0b00101010,
        0b00110001, 0b01001000, 0b11111010, 0b01011000
    )
    assert_equal(reader.read_f64[.big](), Float64(1.2345678987654321e16))


def write_buf(mut buf: ByteBuffer, *bytes: Byte):
    debug_assert(
        len(bytes) <= buf.length(),
        "Buffer overflow: write=", len(bytes), ", capacity=", buf.length()
    )
    for i in range(len(bytes)):
        buf.span(start=i).unsafe_ptr()[] = bytes[i]
