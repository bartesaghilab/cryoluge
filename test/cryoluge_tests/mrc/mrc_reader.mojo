
from std.testing import assert_equal

from cryoluge.math import Vec
from cryoluge.io import FileReader
from cryoluge.image import Image
from cryoluge.mrc import Reader, Mode

from cryoluge_testlib import ModuleTests, TestLocation
comptime tests = ModuleTests(__functions_in_module(), lambda () -> TestLocation: TestLocation())


comptime TEST_FILE = "test/cryoluge_tests/mrc/test.mrc"


def test_dimensions() raises:
    with open(TEST_FILE, "r") as f:
        var file_reader = FileReader(f)
        var mrc_reader = Reader(file_reader)

        assert_equal(mrc_reader.size(), [16, 16, 16])


def test_read_3d_real_int8() raises:
    with open(TEST_FILE, "r") as f:
        var file_reader = FileReader(f)
        var mrc_reader = Reader(file_reader)

        var img = Image[3,.int8](mrc_reader.size(), fill=0)
        mrc_reader.read_3d_real(img)

        assert_equal(img.sizes(), [16, 16, 16])

        # spot-check a few pixels
        assert_equal(img[[0, 0, 0]], 103)
        assert_equal(img[[1, 0, 0]], 100)

        assert_equal(img[[0, 1, 0]], 105)
        assert_equal(img[[1, 1, 0]], 103)

        assert_equal(img[[0, 0, 1]], 105)
        assert_equal(img[[1, 0, 1]], 103)

        assert_equal(img[[15, 15, 15]], 31)


def test_read_2d_real_int8() raises:
    with open(TEST_FILE, "r") as f:
        var file_reader = FileReader(f)
        var mrc_reader = Reader(file_reader)

        var img = Image[2,.int8](mrc_reader.size().project[2](), fill=0)
        mrc_reader.read_2d_real(img)
        
        assert_equal(img.sizes(), [16, 16])

        # spot-check a few pixels
        assert_equal(img[[0, 0]], 103)
        assert_equal(img[[1, 0]], 100)

        # try another slice
        mrc_reader.read_2d_real(img, z=1)
        assert_equal(img[[0, 0]], 105)
        assert_equal(img[[1, 0]], 103)

        # try the last slice
        mrc_reader.read_2d_real(img, z=15)
        assert_equal(img[[15, 15]], 31)
