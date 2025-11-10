from algorithms.alns import ALNS
from algorithms.iasa import IterApproximationSearch


def solve(algorithm_type, ins, slope, intercept, **params):
    """

    :param algorithm_type:
    :param ins:
    :param slope:
    :param intercept:
    :param params:
    :return:
    """
    match algorithm_type:
        case "IASA":
            m = IterApproximationSearch(ins.items, ins.capacity, slope, intercept, **params)
            m.solve()
            return m
        case "ALNS":
            m = ALNS(ins.items, ins.capacity, slope, intercept, **params)
            m.solve()
            return m
        case _:
            raise NotImplementedError("Only 'IASA' and 'ALNS' are supported!")
