
from std.testing import assert_equal, assert_raises

from cryoluge.io import ByteBuffer, BytesReader, Newlines
from cryoluge.test import assert_equal_buffers

from cryoluge_testlib import ModuleTests, TestLocation
comptime tests = ModuleTests(__functions_in_module(), lambda () -> TestLocation: TestLocation())


def test_init() raises:
    var buf: Array[Byte,3] = [1, 2, 3]
    var reader = BytesReader(buf)
    assert_equal(reader.bytes_read(), 0)
    assert_equal(reader.bytes_remaining(), 3)


def test_read_bytes_once() raises:
    var buf: Array[Byte, 3] = [1, 2, 3]
    var reader = BytesReader(buf)
    var read_buf = Array[Byte, 1](fill=0)
    assert_equal(reader.read_bytes(read_buf), 1)
    assert_equal_buffers(read_buf, [1])
    assert_equal(reader.bytes_read(), 1)
    assert_equal(reader.bytes_remaining(), 2)


def test_read_bytes_multiple() raises:

    var buf: Array[Byte, 5] = [1, 2, 3, 4, 5]
    var reader = BytesReader(buf)

    var read1 = Array[Byte, 2](fill=0)
    assert_equal(reader.read_bytes(read1), 2)
    assert_equal_buffers(read1, [1, 2])
    assert_equal(reader.bytes_read(), 2)
    assert_equal(reader.bytes_remaining(), 3)

    var read2 = Array[Byte, 1](fill=0)
    assert_equal(reader.read_bytes(read2), 1)
    assert_equal_buffers(read2, [3])
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 2)

    var read3 = Array[Byte, 2](fill=0)
    assert_equal(reader.read_bytes(read3), 2)
    assert_equal_buffers(read3, [4, 5])
    assert_equal(reader.bytes_read(), 5)
    assert_equal(reader.bytes_remaining(), 0)


def test_read_bytes_overflow() raises:

    var buf: Array[Byte, 3] = [1, 2, 3]
    var reader = BytesReader(buf)

    var read1 = Array[Byte, 4](fill=0)
    with assert_raises():
        _ = reader.read_bytes(read1)

    var read2 = Array[Byte, 3](fill=0)
    assert_equal(reader.read_bytes(read2), 3)
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 0)

    var read3 = Array[Byte, 1](fill=0)
    with assert_raises():
        _ = reader.read_bytes(read3)


def test_read_from_buffer() raises:

    var buf = ByteBuffer(3)
    buf[0] = 1
    buf[1] = 2
    buf[2] = 3
    assert_equal_buffers(buf.span(), [1, 2, 3])

    var reader = BytesReader(buf.span())

    var read1 = Array[Byte, 2](fill=0)
    assert_equal(reader.read_bytes(read1), 2)
    assert_equal_buffers(read1, [1, 2])
    assert_equal(reader.bytes_read(), 2)
    assert_equal(reader.bytes_remaining(), 1)

    assert_equal_buffers(buf.span(), [1, 2, 3])


def test_skip_bytes() raises:

    var buf = Array[Byte, 3](fill=0)
    var reader = BytesReader(buf)

    reader.skip_bytes(1)
    assert_equal(reader.bytes_read(), 1)
    assert_equal(reader.bytes_remaining(), 2)

    with assert_raises():
        reader.skip_bytes(3)
    assert_equal(reader.bytes_read(), 1)
    assert_equal(reader.bytes_remaining(), 2)

    reader.skip_bytes(2)
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 0)

    reader.skip_bytes(0)
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 0)

    with assert_raises():
        reader.skip_bytes(1)
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 0)
    

def test_skip_scalar() raises:

    var buf = Array[Byte, 3](fill=0)
    var reader = BytesReader(buf)

    reader.skip_scalar[DType.int8]()
    assert_equal(reader.bytes_read(), 1)
    assert_equal(reader.bytes_remaining(), 2)

    with assert_raises():
        reader.skip_scalar[DType.int32]()
    assert_equal(reader.bytes_read(), 1)
    assert_equal(reader.bytes_remaining(), 2)

    reader.skip_scalar[DType.int16]()
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 0)

    with assert_raises():
        reader.skip_scalar[DType.int8]()
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 0)


def test_seek_to() raises:

    var buf: Array[Byte, 3] = [1, 2, 3]
    var reader = BytesReader(buf)

    reader.seek_to(0)
    assert_equal(reader.bytes_read(), 0)
    assert_equal(reader.bytes_remaining(), 3)
    assert_equal(reader.read_scalar[DType.uint8](), 1)

    reader.seek_to(1)
    assert_equal(reader.bytes_read(), 1)
    assert_equal(reader.bytes_remaining(), 2)
    assert_equal(reader.read_scalar[DType.uint8](), 2)

    reader.seek_to(2)
    assert_equal(reader.bytes_read(), 2)
    assert_equal(reader.bytes_remaining(), 1)
    assert_equal(reader.read_scalar[DType.uint8](), 3)

    reader.seek_to(3)
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 0)

    with assert_raises():
        reader.seek_to(4)


def test_seek_by() raises:

    var buf: Array[Byte, 3] = [1, 2, 3]
    var reader = BytesReader(buf)

    reader.seek_to(0)
    reader.seek_by(0)
    assert_equal(reader.bytes_read(), 0)
    assert_equal(reader.bytes_remaining(), 3)
    assert_equal(reader.read_scalar[DType.uint8](), 1)

    reader.seek_to(0)
    reader.seek_by(1)
    assert_equal(reader.bytes_read(), 1)
    assert_equal(reader.bytes_remaining(), 2)
    assert_equal(reader.read_scalar[DType.uint8](), 2)

    reader.seek_to(0)
    reader.seek_by(2)
    assert_equal(reader.bytes_read(), 2)
    assert_equal(reader.bytes_remaining(), 1)
    assert_equal(reader.read_scalar[DType.uint8](), 3)

    reader.seek_to(0)
    reader.seek_by(3)
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 0)
    with assert_raises():
        _ = reader.read_scalar[DType.uint8]()

    reader.seek_to(0)
    with assert_raises():
        reader.seek_by(4)

    reader.seek_to(2)
    reader.seek_by(0)
    assert_equal(reader.bytes_read(), 2)
    assert_equal(reader.bytes_remaining(), 1)
    assert_equal(reader.read_scalar[DType.uint8](), 3)

    reader.seek_to(2)
    reader.seek_by(1)
    assert_equal(reader.bytes_read(), 3)
    assert_equal(reader.bytes_remaining(), 0)
    with assert_raises():
        _ = reader.read_scalar[DType.uint8]()

    reader.seek_to(2)
    reader.seek_by(-1)
    assert_equal(reader.bytes_read(), 1)
    assert_equal(reader.bytes_remaining(), 2)
    assert_equal(reader.read_scalar[DType.uint8](), 2)

    reader.seek_to(2)
    reader.seek_by(-2)
    assert_equal(reader.bytes_read(), 0)
    assert_equal(reader.bytes_remaining(), 3)
    assert_equal(reader.read_scalar[DType.uint8](), 1)

    reader.seek_to(2)
    with assert_raises():
        reader.seek_by(-3)


def test_offset() raises:

    var buf: Array[Byte, 3] = [1, 2, 3]
    var reader = BytesReader(buf)

    assert_equal(reader.offset(), 0)

    reader.seek_to(0)
    assert_equal(reader.offset(), 0)

    reader.seek_to(3)
    assert_equal(reader.offset(), 3)

    reader.seek_by(-2)
    assert_equal(reader.offset(), 1)

    assert_equal(reader.read_scalar[DType.uint8](), 2)
    assert_equal(reader.offset(), 2)


def test_read_line() raises:

    comptime A = 0x41
    comptime B = 0x42
    comptime C = 0x43
    comptime LF = Newlines.LineFeed
    comptime CR = Newlines.CarriageReturn

    def read_lines(buf: Array[Byte,_], out lines: List[String]) raises:
        var reader = BytesReader(buf)
        lines = List[String]()
        while True:
            var line = reader.read_line()
            if line is None:
                break
            lines.append(line.take())
    
    # empty buffer
    assert_equal(read_lines([]), [])
    
    # no newlines
    assert_equal(read_lines([A, B, C]), ["ABC"])

    # only line feeds
    assert_equal(read_lines([
        A, B, C, LF
    ]), [
        "ABC"
    ])
    assert_equal(read_lines([
        A, B, C, LF,
        C, B, A
    ]), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        LF, LF, LF
    ]), [
        "",
        "",
        ""
    ])

    # only carraige returns
    assert_equal(read_lines([
        A, B, C, CR
    ]), [
        "ABC"
    ])
    assert_equal(read_lines([
        A, B, C, CR,
        C, B, A
    ]), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        CR,
        CR,
        CR
    ]), [
        "",
        "",
        ""
    ])

    # windows-style newlines
    assert_equal(read_lines([
        A, B, C, CR, LF
    ]), [
        "ABC"
    ])
    assert_equal(read_lines([
        A, B, C, CR, LF,
        C, B, A
    ]), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        CR, LF,
        CR, LF,
        CR, LF
    ]), [
        "",
        "",
        ""
    ])

    # why-not-style newlines
    assert_equal(read_lines([
        A, B, C, LF, CR
    ]), [
        "ABC"
    ])
    assert_equal(read_lines([
        A, B, C, LF, CR,
        C, B, A
    ]), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        LF, CR,
        LF, CR,
        LF, CR
    ]), [
        "",
        "",
        ""
    ])
