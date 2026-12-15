
from std.testing import assert_equal

from cryoluge.math import Vec
from cryoluge.io import ByteBuffer, DynamicByteBuffer, BytesWriter, DynamicBufferWriter, BytesReader
from cryoluge.image import Image
from cryoluge.mrc import MrcReader, Mode, MrcWriter, mrc_size

from cryoluge_testlib import ModuleTests, TestLocation
comptime tests = ModuleTests(__functions_in_module(), lambda () -> TestLocation: TestLocation())


def test_write_3d_real_int8() raises:

    # make a 3D image, set a few pixels
    var img = Image[3,.int8]([16, 16, 16], fill=0)
    img[[1, 2, 3]] = 5
    img[[4, 5, 6]] = 42
    img[[7, 8, 9]] = 7

    # write it to an MRC file
    var buf = ByteBuffer(mrc_size(Mode.Int8, img.sizes()))
    var bytes_writer = BytesWriter(buf.span())
    var mrc_writer = MrcWriter(bytes_writer)
    mrc_writer.set_mode(Mode.Int8)
    mrc_writer.set_size(img.sizes())
    mrc_writer.write_header()
    mrc_writer.write(img)
    _ = mrc_writer
    _ = bytes_writer

    # read it back
    var bytes_reader = BytesReader(buf.span())
    var mrc_reader = MrcReader(bytes_reader)
    assert_equal(mrc_reader.mode(), Mode.Int8)
    assert_equal(mrc_reader.size(), img.sizes())
    mrc_reader.read(img)
    assert_equal(img[[0, 0, 0]], 0)
    assert_equal(img[[1, 2, 3]], 5)
    assert_equal(img[[4, 5, 6]], 42)
    assert_equal(img[[7, 8, 9]], 7)


def test_write_2d_real_float32() raises:

    # make a 2D image, set a few pixels
    var img = Image[2,.float32]([16, 16], fill=0)
    img[[1, 2]] = 5

    # write it to an MRC file
    var buf = ByteBuffer(mrc_size(Mode.Float32, img.sizes().lift(z=3)))
    var bytes_writer = BytesWriter(buf.span())
    var mrc_writer = MrcWriter(bytes_writer)
    mrc_writer.set_mode(Mode.Float32)
    mrc_writer.set_size(img.sizes().lift(z=3))
    mrc_writer.write_header()

    mrc_writer.write(img, z=2)

    # modify the image a bit and write some more slices
    img.fill(0)
    img[[3, 4]] = 42
    mrc_writer.write(img, z=1)

    img.fill(0)
    img[[5, 6]] = 7
    mrc_writer.write(img, z=0)

    _ = mrc_writer
    _ = bytes_writer

    # read the slices back
    var bytes_reader = BytesReader(buf.span())
    var mrc_reader = MrcReader(bytes_reader)
    assert_equal(mrc_reader.mode(), Mode.Float32)
    assert_equal(mrc_reader.size(), img.sizes().lift(z=3))

    mrc_reader.read(img, z=0)
    assert_equal(img[[0, 0]], 0)
    assert_equal(img[[5, 6]], 7)

    mrc_reader.read(img, z=1)
    assert_equal(img[[0, 0]], 0)
    assert_equal(img[[3, 4]], 42)

    mrc_reader.read(img, z=2)
    assert_equal(img[[0, 0]], 0)
    assert_equal(img[[1, 2]], 5)


def test_append_2d_real_float32() raises:

    # make a 2D image, set a few pixels
    var img = Image[2,.float32]([16, 16], fill=0)
    img[[1, 2]] = 5

    # append it to an MRC file
    var buf = DynamicByteBuffer()
    var bytes_writer = DynamicBufferWriter(buf)
    var mrc_writer = MrcWriter(bytes_writer)
    mrc_writer.append(img)

    # modify the image a bit and write some more slices
    img.fill(0)
    img[[3, 4]] = 42
    mrc_writer.append(img)

    img.fill(0)
    img[[5, 6]] = 7
    mrc_writer.append(img)

    # close the writer
    mrc_writer.write_header()
    _ = mrc_writer
    _ = bytes_writer

    # read the slices back
    var bytes_reader = BytesReader(buf.span())
    var mrc_reader = MrcReader(bytes_reader)
    assert_equal(mrc_reader.mode(), Mode.Float32)
    assert_equal(mrc_reader.size(), img.sizes().lift(z=3))

    mrc_reader.read(img, z=0)
    assert_equal(img[[0, 0]], 0)
    assert_equal(img[[1, 2]], 5)

    mrc_reader.read(img, z=1)
    assert_equal(img[[0, 0]], 0)
    assert_equal(img[[3, 4]], 42)

    mrc_reader.read(img, z=2)
    assert_equal(img[[0, 0]], 0)
    assert_equal(img[[5, 6]], 7)
