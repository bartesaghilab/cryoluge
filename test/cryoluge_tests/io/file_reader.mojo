
from std.io import FileHandle
from std.tempfile import NamedTemporaryFile
from std.testing import assert_equal, assert_raises

from cryoluge.io import FileReader, Newlines
from cryoluge.test import assert_equal_buffers

from cryoluge_testlib import ModuleTests, TestLocation, file_handle
comptime tests = ModuleTests(__functions_in_module(), lambda () -> TestLocation: TestLocation())


def test_read_bytes() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([5])
        _ = f.seek(0)
        var reader = FileReader(file_handle(f))
        var buf = Array[Byte, 1](fill=0)
        assert_equal(reader.read_bytes(buf), 1)
        assert_equal_buffers(buf, [5])


def test_read_bytes_partial() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3])
        _ = f.seek(0)
        var reader = FileReader(file_handle(f), buf_size=2)
        var buf = Array[Byte, 3](fill=0)
        assert_equal(reader.read_bytes(buf), 2)
        assert_equal_buffers(buf, [1, 2, 0])


def test_read_bytes_partial_leftovers() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3, 4])
        _ = f.seek(0)
        var reader = FileReader(file_handle(f), buf_size=2)

        var buf1 = Array[Byte, 1](fill=0)
        assert_equal(reader.read_bytes(buf1), 1)
        assert_equal_buffers(buf1, [1])

        var buf2 = Array[Byte, 3](fill=0)
        assert_equal(reader.read_bytes(buf2), 3)
        assert_equal_buffers(buf2, [2, 3, 4])


def test_read_bytes_eof() raises:
    with NamedTemporaryFile(mode="rw") as f:
        var reader = FileReader(file_handle(f))

        var buf1 = Array[Byte, 1](fill=0)
        assert_equal(reader.read_bytes(buf1), 0)
        assert_equal_buffers(buf1, [0])


def test_read_bytes_leftovers_eof() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3])
        _ = f.seek(0)
        var reader = FileReader(file_handle(f), buf_size=2)

        var buf1 = Array[Byte, 1](fill=0)
        assert_equal(reader.read_bytes(buf1), 1)
        assert_equal_buffers(buf1, [1])

        var buf2 = Array[Byte, 3](fill=0)
        assert_equal(reader.read_bytes(buf2), 2)
        assert_equal_buffers(buf2, [2, 3, 0])

        var buf3 = Array[Byte, 1](fill=0)
        assert_equal(reader.read_bytes(buf3), 0)
        assert_equal_buffers(buf3, [0])


def test_read_bytes_exact() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3, 4, 5])

        _ = f.seek(0)
        var reader = FileReader(file_handle(f), buf_size=2)
        var buf1 = Array[Byte, 1](fill=0)
        reader.read_bytes_exact(buf1)
        assert_equal_buffers(buf1, [1])

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        var buf2 = Array[Byte, 2](fill=0)
        reader.read_bytes_exact(buf2)
        assert_equal_buffers(buf2, [1, 2])

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        var buf3 = Array[Byte, 3](fill=0)
        reader.read_bytes_exact(buf3)
        assert_equal_buffers(buf3, [1, 2, 3])

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        var buf4 = Array[Byte, 4](fill=0)
        reader.read_bytes_exact(buf4)
        assert_equal_buffers(buf4, [1, 2, 3, 4])

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        var buf5 = Array[Byte, 5](fill=0)
        reader.read_bytes_exact(buf5)
        assert_equal_buffers(buf5, [1, 2, 3, 4, 5])

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        var buf6 = Array[Byte, 6](fill=0)
        with assert_raises():
            reader.read_bytes_exact(buf6)
        assert_equal_buffers(buf6, [1, 2, 3, 4, 5, 0])


def test_read_scalar() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([5])
        _ = f.seek(0)
        var reader = FileReader(file_handle(f))
        assert_equal(reader.read_scalar[DType.uint8](), UInt8(5))


def test_read_scalars() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([5, 0, 42, 0])
        _ = f.seek(0)
        var reader = FileReader(file_handle(f), buf_size=2)
        assert_equal(reader.read_scalar[DType.uint16](), UInt16(5))
        assert_equal(reader.read_scalar[DType.uint16](), UInt16(42))


def test_read_scalars_leftover_copy() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([5, 42, 0, 7])
        _ = f.seek(0)
        var reader = FileReader(file_handle(f), buf_size=2)
        assert_equal(reader.read_scalar[DType.uint8](), UInt8(5))
        assert_equal(reader.read_scalar[DType.uint16](), UInt16(42))
        assert_equal(reader.read_scalar[DType.uint8](), UInt8(7))


def test_skip_bytes() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3, 4])

        _ = f.seek(0)
        var reader = FileReader(file_handle(f), buf_size=2)
        reader.skip_bytes(1)
        assert_equal(reader.read_scalar[DType.uint8](), 2)

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        reader.skip_bytes(2)
        assert_equal(reader.read_scalar[DType.uint8](), 3)

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        reader.skip_bytes(3)
        assert_equal(reader.read_scalar[DType.uint8](), 4)

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        reader.skip_bytes(4)
        with assert_raises():
            _ = reader.read_scalar[DType.uint8]()

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        reader.skip_bytes(5)
        with assert_raises():
            _ = reader.read_scalar[DType.uint8]()


def test_skip_bytes_offset() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3, 4])

        _ = f.seek(0)
        var reader = FileReader(file_handle(f), buf_size=2)
        reader.skip_bytes(1)
        reader.skip_bytes(1)
        assert_equal(reader.read_scalar[DType.uint8](), 3)

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        reader.skip_bytes(1)
        reader.skip_bytes(2)
        assert_equal(reader.read_scalar[DType.uint8](), 4)

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        reader.skip_bytes(1)
        reader.skip_bytes(3)
        with assert_raises():
            _ = reader.read_scalar[DType.uint8]()

        _ = f.seek(0)
        reader = FileReader(file_handle(f), buf_size=2)
        reader.skip_bytes(1)
        reader.skip_bytes(4)
        with assert_raises():
            _ = reader.read_scalar[DType.uint8]()


def test_skip_scalar() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3])

        _ = f.seek(0)
        var reader = FileReader(file_handle(f))
        reader.skip_scalar[DType.int8]()
        assert_equal(reader.read_scalar[DType.uint8](), 2)


def test_seek_to() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3])
        var reader = FileReader(file_handle(f))

        reader.seek_to(0)
        assert_equal(reader.read_scalar[DType.uint8](), 1)

        reader.seek_to(1)
        assert_equal(reader.read_scalar[DType.uint8](), 2)

        reader.seek_to(2)
        assert_equal(reader.read_scalar[DType.uint8](), 3)

        reader.seek_to(3)
        with assert_raises():
            _ = reader.read_scalar[DType.uint8]()

        reader.seek_to(4)
        with assert_raises():
            _ = reader.read_scalar[DType.uint8]()


def test_seek_by() raises:
    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3])
        var reader = FileReader(file_handle(f))

        reader.seek_to(0)
        reader.seek_by(0)
        assert_equal(reader.read_scalar[DType.uint8](), 1)

        reader.seek_to(0)
        reader.seek_by(1)
        assert_equal(reader.read_scalar[DType.uint8](), 2)

        reader.seek_to(0)
        reader.seek_by(2)
        assert_equal(reader.read_scalar[DType.uint8](), 3)

        reader.seek_to(0)
        reader.seek_by(3)
        with assert_raises():
            _ = reader.read_scalar[DType.uint8]()

        reader.seek_to(0)
        reader.seek_by(4)
        with assert_raises():
            _ = reader.read_scalar[DType.uint8]()

        reader.seek_to(2)
        reader.seek_by(0)
        assert_equal(reader.read_scalar[DType.uint8](), 3)

        reader.seek_to(2)
        reader.seek_by(1)
        with assert_raises():
            _ = reader.read_scalar[DType.uint8]()

        reader.seek_to(2)
        reader.seek_by(-1)
        assert_equal(reader.read_scalar[DType.uint8](), 2)

        reader.seek_to(2)
        reader.seek_by(-2)
        assert_equal(reader.read_scalar[DType.uint8](), 1)

        reader.seek_to(2)
        with assert_raises():
            reader.seek_by(-3)


def test_offset() raises:

    with NamedTemporaryFile(mode="rw") as f:
        f.write_bytes([1, 2, 3])
        var reader = FileReader(file_handle(f))
        _ = f.seek(0)
    
        assert_equal(reader.offset(), 0)

        reader.seek_to(0)
        assert_equal(reader.offset(), 0)

        reader.seek_to(3)
        assert_equal(reader.offset(), 3)

        reader.seek_by(-2)
        assert_equal(reader.offset(), 1)

        assert_equal(reader.read_scalar[DType.uint8](), 2)
        assert_equal(reader.offset(), 2)

        # TODO: test more code paths in read_bytes() ?


def test_read_line() raises:

    comptime A = 0x41
    comptime B = 0x42
    comptime C = 0x43
    comptime LF = Newlines.LineFeed
    comptime CR = Newlines.CarriageReturn

    def read_lines(buf: Array[Byte,_], *, buf_size: Int, out lines: List[String]) raises:

        with NamedTemporaryFile(mode="rw") as f:
            f.write_bytes(buf)
            _ = f.seek(0)
            var reader = FileReader(file_handle(f), buf_size=buf_size)

            lines = List[String]()
            while True:
                var line = reader.read_line()
                if line is None:
                    break
                lines.append(line.take())

    # empty buffer
    assert_equal(read_lines([], buf_size=5), [])
    
    # no newlines
    assert_equal(read_lines([A, B, C], buf_size=5), ["ABC"])
    assert_equal(read_lines([A, B, C, A, B], buf_size=2), ["ABCAB"])
    assert_equal(read_lines([A, B, C, A, B, C], buf_size=2), ["ABCABC"])

    # only line feeds
    assert_equal(read_lines([
        A, B, C, LF
    ], buf_size=16), [
        "ABC"
    ])
    assert_equal(read_lines([
        A, B, C, LF,
        C, B, A
    ], buf_size=16), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        LF, LF, LF
    ], buf_size=16), [
        "",
        "",
        ""
    ])

    # only carraige returns
    assert_equal(read_lines([
        A, B, C, CR
    ], buf_size=16), [
        "ABC"
    ])
    assert_equal(read_lines([
        A, B, C, CR,
        C, B, A
    ], buf_size=16), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        CR,
        CR,
        CR
    ], buf_size=16), [
        "",
        "",
        ""
    ])

    # windows-style newlines
    assert_equal(read_lines([
        A, B, C, CR, LF
    ], buf_size=16), [
        "ABC"
    ])
    assert_equal(read_lines([
        A, B, C, CR, LF,
        C, B, A
    ], buf_size=16), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        CR, LF,
        CR, LF,
        CR, LF
    ], buf_size=16), [
        "",
        "",
        ""
    ])

    # why-not-style newlines
    assert_equal(read_lines([
        A, B, C, LF, CR
    ], buf_size=16), [
        "ABC"
    ])
    assert_equal(read_lines([
        A, B, C, LF, CR,
        C, B, A
    ], buf_size=16), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        LF, CR,
        LF, CR,
        LF, CR
    ], buf_size=16), [
        "",
        "",
        ""
    ])

    # try different chunk boundaries
    assert_equal(read_lines([
        A, B, C, LF,
        C, B, A, LF
    ], buf_size=1), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        A, B, C, LF,
        C, B, A, LF
    ], buf_size=2), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        A, B, C, LF,
        C, B, A, LF
    ], buf_size=3), [
        "ABC",
        "CBA"
    ])
    assert_equal(read_lines([
        A, B, C, LF,
        C, B, A, LF
    ], buf_size=4), [
        "ABC",
        "CBA"
    ])

    # split a newline across a chunk boundary
    assert_equal(read_lines([
        A, B, C, CR, LF,
        C, B, A
    ], buf_size=4), [
        "ABC",
        "CBA"
    ])
