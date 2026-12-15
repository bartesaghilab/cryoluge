
from std.math import sqrt, floor

from cryoluge.math import Vec
from cryoluge.fft import FFTCoords


struct FourierShells[dim: Int, dtype: DType](
    Copyable,
    Movable,
    Sized
) where dtype.is_floating_point():
    """
    Calculates Fourier shell indices based on frequency coordinates.

    `count` gives the number of Fourier shells that completely fit within the Fourier space.
    Frequency coordinates are normalized such that the distance from
    the center of the Fourier space to any edge is 0.5.
    The frequency distance to the corner depends on the dimensionality of the space:
        2D: sqrt(2)/2 or about 0.707
        3D: sqrt(3)/2 or about 0.866
    
    The shell index is calculated as a proportion of the number
    of shells at unity, ie, when the frequency dist is 1.
    """

    var count_at_edge: Scalar[Self.dtype]
    """The number of shells to completely fit in the Fourier area or volume."""

    var _edge_offset: Scalar[Self.dtype]

    comptime _dim_factor = sqrt(Scalar[Self.dtype](Self.dim))

    def __init__(out self, *, count_at_edge: Scalar[Self.dtype]):
        self.count_at_edge = count_at_edge
        self._edge_offset = 0

    def __init__(out self, *, size_real: Int):
        """Creates a number of Fourier shells equal to the Fourier half-width in pixels, including the center."""

        var coords = FFTCoords[1]([size_real])
        self = Self(count_at_edge = Scalar[Self.dtype](coords.sizes_fourier().x()))

        # offset the center shell
        self._edge_offset = -1

    def __init__(out self, *, count_at_edge: Int):
        self = Self(count_at_edge=Scalar[Self.dtype](count_at_edge))

    def __init__(out self, *, count_at_corner: Scalar[Self.dtype]):
        self = Self(
            # convert the corner count to an edge count
            count_at_edge=count_at_corner/Self._dim_factor
        )

    def __init__(out self, *, count_at_corner: Int):
        self = Self(count_at_corner=Scalar[Self.dtype](count_at_corner))

    def count_at_unity(self) -> Scalar[Self.dtype]:
        """The number of shells in the normalized frequency range [0,1]."""
        return 2*(self.count_at_edge + self._edge_offset)

    def count_at_corner(self) -> Scalar[Self.dtype]:
        return self.count_at_edge*Self._dim_factor

    def as_dim[new_dim: Int](self) -> FourierShells[new_dim,Self.dtype]:
        return FourierShells[new_dim](count_at_edge=self.count_at_edge)

    def shelli(
        self,
        *,
        freq_norm: Scalar[Self.dtype],
        out shelli: Int
    ):
        """Returns the index of the Fourier shell at the given normalized frequency."""
        shelli = Int(freq_norm*self.count_at_unity())
    
    def shelli(
        self,
        *,
        freq_norm2: Scalar[Self.dtype],
        out shelli: Int
    ):
        """Returns the index of the Fourier shell at the given squared normalized frequency."""
        shelli = self.shelli(freq_norm=sqrt(freq_norm2))

    def shelli(
        self,
        *,
        freq_norm_lerp: Scalar[Self.dtype],
        out result: ShelliLerp[Self.dtype]
    ):
        """
        Returns the two shell indices, with linearly interpolated weights,
        corresponding to the given normalized frequency.
        """
        var num_shells = freq_norm_lerp*self.count_at_unity()
        var shelli_lo = Int(floor(num_shells))

        debug_assert(
            shelli_lo >= 0 and shelli_lo <= self.shelli_max(),
            t"normalized frequency {freq_norm_lerp} out of range: [0, {self.shelli_max()}]"
        )

        if shelli_lo == self.shelli_max():
            # last shell: nothing to interpolate
            result = ShelliLerp[Self.dtype](
                shelli=[shelli_lo, shelli_lo],
                weight=[1.0, 0.0]
            )
        else:
            # between two shells: do the interpolation
            var shelli_hi = shelli_lo + 1
            var weight_hi = num_shells - Scalar[Self.dtype](shelli_lo)
            var weight_lo = 1.0 - weight_hi
            result = ShelliLerp(
                shelli=[shelli_lo, shelli_hi],
                weight=[weight_lo, weight_hi]
            )

    def shell_width(
        self,
        out shell_width: Scalar[Self.dtype]
    ):
        """Returns the width of a Fourier shell in normalized frequency coordinates."""
        shell_width = 1.0/self.count_at_unity()

    def freq_norm_lo(
        self,
        shelli: Int,
        out freq: Scalar[Self.dtype]
    ):
        """Returns the low normalized frequency boundary of the given shell."""
        freq = Scalar[Self.dtype](shelli)/self.count_at_unity()

    def freq_norm_hi(
        self,
        shelli: Int,
        out freq: Scalar[Self.dtype]
    ):
        """Returns the high normalized frequency boundary of the given shell."""
        freq = self.freq_norm_lo(shelli + 1)

    def freq_norm_max(self, out freq_norm_max: Scalar[Self.dtype]):
        """Returns the normalized frequency at the corner of Fourier space farthest from the center."""
        freq_norm_max = Self._dim_factor/2
    
    def shelli_max(self, out shelli_max: Int):
        """Returns the index of the Fourier shell at the corner of Fourier space farthest from the center."""
        shelli_max = self.shelli(freq_norm=self.freq_norm_max())

    def shelli_last(self, out shelli_last: Int):
        """Returns the index of the last Fourier shell that completely fits within the Fourier area or volume."""
        shelli_last = Int(round(self.count_at_edge)) - 1

    def __len__(self) -> Int:
        """
        Returns the number of Fourier shells that can fit, at least partially, in the Fourier space.
        ie, includes shells reaching into the corners of the space.
        """
        return self.shelli_max() + 1


@fieldwise_init
struct ShelliLerp[dtype: DType](
    Copyable,
    Movable
):
    var shelli: Array[Int,2]
    var weight: Array[Scalar[Self.dtype],2]
