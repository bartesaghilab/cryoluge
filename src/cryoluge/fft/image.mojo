
from std.math import pi, cos, sin, floor

from cryoluge.math import Vec, ComplexScalar, Matrix
from cryoluge.image import Image, ComplexImage
from cryoluge.image.analysis import FourierShells
from cryoluge.fft.coords import FFTCoords


struct FFTImage[
    dim: Int,
    dtype: DType
](Copyable, Movable)
    where dim > 0:
    """
    A thin wrapper around ComplexImage that remembers the real sizes,
    to enable coordinate transfomrations between real-space and fourier-space.
    """

    var sizes_real: Vec[Self.dim,.int]
    var complex: ComplexImage[Self.dim, Self.dtype]

    comptime Vec = ComplexImage[Self.dim, Self.dtype].Vec
    comptime PixelType = ComplexImage[Self.dim, Self.dtype].PixelType
    comptime PixelVec = ComplexImage[Self.dim, Self.dtype].PixelVec
    comptime ScalarType = ComplexImage[Self.dim, Self.dtype].ScalarType
    comptime ScalarVec = ComplexImage[Self.dim, Self.dtype].ScalarVec

    def __init__(
        out self,
        *,
        sizes_real: Self.Vec[.int],
        uninitialized: Bool,
        alignment: Optional[Int] = None
    ):
        self.sizes_real = sizes_real.copy()
        var fft_coords = FFTCoords(sizes_real)
        self.complex = ComplexImage[Self.dim,Self.dtype](
            fft_coords.sizes_fourier(),
            uninitialized=True,
            alignment=alignment
        )

    def __init__(
        out self,
        *,
        sizes_real: Self.Vec[.int],
        fill: Self.PixelType,
        alignment: Optional[Int] = None
    ):
        self = Self(sizes_real=sizes_real, uninitialized=True, alignment=alignment)
        self.complex.fill(fill)

    def __init__(
        out self,
        real: Image[Self.dim,Self.dtype],
        *,
        uninitialized: Bool
    ):
        self = Self(sizes_real=real.sizes(), uninitialized=uninitialized, alignment=real.alignment())

    def __init__(
        out self,
        real: Image[Self.dim,Self.dtype],
        *,
        fill: Self.PixelType
    ):
        self = Self(sizes_real=real.sizes(), fill=fill, alignment=real.alignment())

    def coords(self) -> FFTCoords[Self.dim]:
        return FFTCoords(self.sizes_real)

    def crop(
        self,
        *,
        mut to: Self,
        out_of_range: Self.PixelType = Self.PixelType(0, 0)
    ):
        ref dst = to
        ref src = self

        var coords_dst = dst.coords()
        var coords_src = src.coords()

        # sample into the dst image
        for i_dst in dst.complex.pixels().iterate():
            var i_src = coords_src.maybe_f2i(coords_dst.i2f(i_dst))
            if i_src is not None:
                dst.complex[i_dst] = src.complex[i_src.value()]
            else:
                dst.complex[i_dst] = out_of_range

    def find(
        self,
        *,
        f: Self.Vec[.int],
        out v: Optional[Self.PixelType]
    ):
        var i = self.coords().maybe_f2i(f)
        if i is None:
            v = None
        else:
            v = self.complex.get(i.value())
            if v is not None and self.coords().needs_conjugation(f=f):
                v = v.value().conj()

    def get[*, or_else: Self.PixelType = Self.PixelType(0, 0)](
        self,
        *,
        f: Self.Vec[.int],
        out v: Self.PixelType
    ):
        # NOTE: manually inlining all the FFTCoords operations here and simplifying
        #       can't seem to beat the compiler's optimizations, so go mojo! =D
        var i = self.coords().maybe_f2i(f)
        if i is None:
            v = materialize[or_else]()
        else:
            v = self.complex.get[or_else=or_else](i.value())
            if self.coords().needs_conjugation(f=f):
                v = v.conj()

    def get[
        *,
        or_else: Self.PixelType = Self.PixelType(0, 0),
        dtype_coords: DType = DType.float32
    ](
        self,
        *,
        f_lerp: Vec[Self.dim,dtype_coords],
        out pixel: Self.PixelType
    ):
        # discretize the frequency coordinates, and keep track of distances
        var start = Self.Vec[.int](uninitialized=True)
        var dists = Vec[Self.dim,dtype_coords](uninitialized=True)
        comptime for d in range(Self.dim):
            var floor = floor(f_lerp[d])
            start[d] = Int(floor)
            dists[d] = f_lerp[d] - floor

        pixel = Self.PixelType(0, 0)

        comptime for delta in Delta[Self.dim,dtype_coords].build():
            var f_sample = start + materialize[delta.pos]()
            var v = self.get[or_else=or_else](f=f_sample)
            var weight = Scalar[Self.dtype]((dists*materialize[delta.dir]() + materialize[delta.pos_f]()).product())
            pixel = pixel + v*weight


struct FFTImageReal[
    dim: Int,
    dtype: DType
](Copyable, Movable)
    where dim > 0:
    """
    A thin wrapper around Image that behaves just like FFTImage,
    but with only scalar storage at each pixel, instead of complex.
    """

    var sizes_real: Vec[Self.dim,.int]
    var real: Image[Self.dim, Self.dtype]

    comptime Vec = Image[Self.dim, Self.dtype].Vec
    comptime PixelType = Image[Self.dim, Self.dtype].PixelType
    comptime PixelVec = Image[Self.dim, Self.dtype].PixelVec

    def __init__(
        out self,
        *,
        sizes_real: Self.Vec[.int],
        uninitialized: Bool,
        alignment: Optional[Int] = None
    ):
        self.sizes_real = sizes_real.copy()
        var fft_coords = FFTCoords(sizes_real)
        self.real = Image[Self.dim,Self.dtype](
            fft_coords.sizes_fourier(),
            uninitialized=True,
            alignment=alignment
        )

    def __init__(
        out self,
        *,
        sizes_real: Self.Vec[.int],
        fill: Self.PixelType,
        alignment: Optional[Int] = None
    ):
        self = Self(sizes_real=sizes_real, uninitialized=True, alignment=alignment)
        self.real.fill(fill)

    def coords(self) -> FFTCoords[Self.dim]:
        return FFTCoords(self.sizes_real)

    def find(
        self,
        *,
        f: Self.Vec[.int],
        out v: Optional[Self.PixelType]
    ):
        var i = self.coords().maybe_f2i(f)
        if i is None:
            v = None
        else:
            v = self.real.get(i.value())

    def get[*, or_else: Self.PixelType = Self.PixelType(0)](
        self,
        *,
        f: Self.Vec[.int],
        out v: Self.PixelType
    ):
        var i = self.coords().maybe_f2i(f)
        if i is None:
            v = materialize[or_else]()
        else:
            v = self.real.get[or_else=or_else](i.value())

    def radial_mean(self) -> RadialMean[Self.dtype]
        where self.dtype.is_floating_point():

        var shells = FourierShells[Self.dim,Self.dtype](size_real=self.sizes_real[0])

        # allocate temp storage in 64-bit, for accumulating sums
        var sum = Image(sizes=Vec[1](x=shells.shelli_max() + 1), fill=0.0)
        var weight_sum = Image(sizes=Vec[1](x=shells.shelli_max() + 1), fill=0.0)

        var coords = self.coords()
        for i in self.real.pixels().iterate():
            var f = coords.i2f(i)

            if coords.is_redundant(f=f):
                continue

            # linearly interpolate the normalized frequency distance from the center
            var freq_norm = coords.f_norm[Self.dtype](f=f).len()
            var lerp = shells.shelli(freq_norm_lerp=freq_norm)

            # accumulate the image pixel fractions, and the weights too
            var v = self.real[i=i]
            comptime for i in range(0, 1):
                sum[i=lerp.shelli[i]] += Float64(v*lerp.weight[i])
                weight_sum[i=lerp.shelli[i]] += Float64(lerp.weight[i])

        # compute the mean
        var mean = Image(sizes=Vec[1](x=shells.shelli_max() + 1), fill=Scalar[Self.dtype](0.0))
        for shelli in range(0, shells.shelli_max() + 1):
            mean[i=shelli] = Scalar[Self.dtype]( sum[i=shelli]/weight_sum[i=shelli] )
        
        return RadialMean(shells.as_dim[1](), mean^)


@fieldwise_init
struct RadialMean[dtype: DType](Copyable, Movable)
    where dtype.is_floating_point():
    
    var shells: FourierShells[1,Self.dtype]
    var mean: Image[1,Self.dtype]


@fieldwise_init
struct Delta[
    dim: Int,
    dtype: DType
](
    Copyable,
    Movable,
    Equatable,
    Writable
):
    var d: Int
    var pos: Vec[Self.dim, .int]
    """[0], unless flipped, then 1@d."""
    var pos_f: Vec[Self.dim, Self.dtype]
    """[1], unless flipped, then 0@d."""
    var dir: Vec[Self.dim, Self.dtype]
    """[-1], unless flipped, then 1@d."""

    @staticmethod
    def build(out deltas: List[Self]):
        deltas = [Self()]
        for d in range(Self.dim):
            for i in range(len(deltas)):
                var delta = deltas[i].copy()
                delta.d = d
                delta.flip()
                deltas.append(delta^)

    @staticmethod
    def dir_pos[num_samples: Int](
        deltas: List[Self],
        out dir_pos: Tuple[SIMD[Self.dtype,num_samples], SIMD[Self.dtype,num_samples]]
    ):
        var dir = SIMD[Self.dtype,num_samples](0)
        var pos = SIMD[Self.dtype,num_samples](0)
        for s in range(num_samples):
            ref delta = deltas[s]
            dir[s] = delta.dir[delta.d]
            pos[s] = Scalar[Self.dtype](delta.pos[delta.d])
        dir_pos = (dir, pos)

    def __init__(out self):
        self.d = 0
        self.pos = Vec[Self.dim, .int](fill=0)
        self.pos_f = Vec[Self.dim, Self.dtype](fill=1)
        self.dir = Vec[Self.dim, Self.dtype](fill=-1)

    def flip(mut self):
        self.pos[self.d] = 1
        self.pos_f[self.d] = 0
        self.dir[self.d] = 1

    def __eq__(self, rhs: Self) -> Bool:
        return self.pos == rhs.pos

    def write_to[W: Writer](self, mut writer: W):
        writer.write("Delta[pos=", self.pos, ", pos_f=", self.pos_f, ", dir=", self.dir, "]")
