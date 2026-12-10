
from std.math import sqrt

from cryoluge.math.vec import Vec
from cryoluge.math.units import Unit, UnitType


@fieldwise_init
struct MinMax[dtype: DType](
    Copyable,
    Movable
):
    var min: Scalar[Self.dtype]
    var max: Scalar[Self.dtype]

    @staticmethod
    def start() -> MinMaxAccumulator[Self.dtype]:
        return MinMaxAccumulator[Self.dtype]()

    def normalize(self, v: Scalar[Self.dtype]) -> Scalar[Self.dtype]
        where Self.dtype.is_floating_point():
        
        return (v - self.min)/(self.max - self.min)


struct MinMaxAccumulator[dtype: DType](
    Copyable,
    Movable
):
    var _min: Optional[Scalar[Self.dtype]]
    var _max: Optional[Scalar[Self.dtype]]

    def __init__(out self):
        self._min = None
        self._max = None

    def add(mut self, v: Scalar[Self.dtype]):
        if self._min is None or v < self._min.value():
            self._min = v
        if self._max is None or v > self._max.value():
            self._max = v

    def finish(var self) -> Optional[MinMax[Self.dtype]]:
        if self._min is None or self._max is None:
            return None
        else:
            return MinMax[Self.dtype](self._min.value(), self._max.value())


struct Mean(
    Copyable,
    Movable
):
    var count: Int
    var mean: Float64

    @staticmethod
    def start() -> MeanAccumulator:
        return MeanAccumulator()

    def __init__(out self, count: Int, mean: Float64):
        self.count = count
        self.mean = mean


struct MeanAccumulator(
    Copyable,
    Movable
):
    var _count: Int
    var _sum: Float64

    def __init__(out self):
        self._count = 0
        self._sum = 0.0

    def add[dtype: DType](mut self, v: Scalar[dtype]):
        self.add(Float64(v))

    def add(mut self, v: Float64):
        self._count += 1
        self._sum += v
    
    def finish(var self) -> Mean:
        var mean = self._sum/Float64(self._count)
        return Mean(self._count, mean)


struct MeanVariance(
    Copyable,
    Movable
):
    var count: Int
    var mean: Float64
    var variance: Float64
    var std_dev: Float64

    @staticmethod
    def start() -> MeanVarianceAccumulator:
        return MeanVarianceAccumulator()

    def __init__(out self, count: Int, mean: Float64, variance: Float64):
        self.count = count
        self.mean = mean
        self.variance = variance
        self.std_dev = sqrt(variance)


struct MeanVarianceAccumulator(
    Copyable,
    Movable
):
    var _count: Int
    var _sum: Float64
    var _sum2: Float64

    def __init__(out self):
        self._count = 0
        self._sum = 0.0
        self._sum2 = 0.0

    def add[dtype: DType](mut self, v: Scalar[dtype]):
        self.add(Float64(v))

    def add(mut self, v: Float64):
        self._count += 1
        self._sum += v
        self._sum2 += v**2
    
    def finish(var self) -> MeanVariance:
        var count = Float64(self._count)
        var mean = self._sum/count
        var variance = self._sum2/count - mean**2
        return MeanVariance(self._count, mean, variance)


@fieldwise_init
struct MeanVarianceVec[dim: Int, dtype: DType](
    Copyable,
    Movable
) where dim > 0 and dtype.is_floating_point():

    var count: Int
    var mean: Self.V
    var variance: Self.V

    comptime V = Vec[Self.dim,Self.dtype]

    @staticmethod
    def start() -> MeanVarianceVecAccumulator[Self.dim,Self.dtype]:
        return MeanVarianceVecAccumulator[Self.dim,Self.dtype]()


struct MeanVarianceVecAccumulator[dim: Int, dtype: DType](
    Copyable,
    Movable
) where dim > 0 and dtype.is_floating_point():

    var _dims: Array[MeanVarianceAccumulator,Self.dim]

    comptime V = Vec[Self.dim,Self.dtype]

    def __init__(out self):
        self._dims = Array[MeanVarianceAccumulator,Self.dim](uninitialized=True)
        comptime for d in range(Self.dim):
            self._dims[d] = MeanVariance.start()

    def add(mut self, v: Self.V):
        comptime for d in range(Self.dim):
            self._dims[d].add(v[d])
    
    def finish(var self) -> MeanVarianceVec[Self.dim,Self.dtype]:

        var count = 0
        var mean = Self.V(fill=0)
        var variance = Self.V(fill=0)

        comptime for d in range(Self.dim):
            var mean_var = self._dims[d].copy().finish()
            count = mean_var.count
            mean[d] = Scalar[Self.dtype](mean_var.mean)
            variance[d] = Scalar[Self.dtype](mean_var.variance)

        return MeanVarianceVec[Self.dim,Self.dtype](count, mean^, variance^)
