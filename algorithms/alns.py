import time
from copy import deepcopy
from typing import Iterable

from pymoo.util.misc import to_numpy

from algorithms.pack_item import pack_item, can_accommodate, get_2d_item, SpaceBased
from algorithms.bpp2d import BestFitPackBin
import numpy as np
from abc import abstractmethod, ABC

from pymoo.core.repair import Repair
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.sampling import Sampling
from pymoo.optimize import minimize
from pymoo.core.infill import InfillCriterion

from pymoo.algorithms.base.local import LocalSearch
from pymoo.util.termination.collection import TerminationCollection
from pymoo.util.termination.max_time import TimeBasedTermination
from pymoo.core.replacement import is_better
from pymoo.util.termination.sliding_window_termination import SlidingWindowTermination
from pymoo.util.termination.max_gen import MaximumGenerationTermination
from pymoo.core.population import pop_from_array_or_individual
from pymoo.config import Config
Config.show_compile_hint = False

Item = get_2d_item()


class Schedule:
    def __init__(self, problem):
        self.problem = problem

        self.batches = {m: {} for m in range(self.problem.capacity.shape[0])}  # m -> k -> pattern
        self.batch_processing = {m: {} for m in self.batches.keys()}  # processing time of each batch
        self.ct = {m: 0 for m in self.batches.keys()}  # completion time of each machine
        self.batch_family = {m: {} for m in self.batches.keys()}  # family of each batch
        self.batch_area = {m: {} for m in self.batches.keys()}
        self.makespan = 0

        self.match = {m: {} for m in self.batches.keys()}

    def check_consistency(self, pop):
        for j, ele in enumerate(pop[0].get("X")):
            m, k = self.problem.decode(ele)
            items_id = [cor.id for cor in self.batches[m][k].results]
            assert j in items_id, "j={} and items id={}".format(j, items_id)

    def score_func(self, item, m, k, is_new_batch=False, score_type='greedy'):
        w, h, p = item[1:4]
        if score_type == 'greedy':
            if is_new_batch:
                return -max(0, self.ct[m] + p + self.problem.intercept + self.problem.slope - self.makespan)
            return -max(0,
                        self.ct[m] + max(p - self.batch_processing[m][k],
                                         0) + self.problem.slope - self.makespan)
        elif score_type == 'rule_based':
            alpha = 0.6
            width, height = self.problem.capacity[m]

            if is_new_batch:
                score = alpha * p + (1 - alpha) * (width * height - w * h)
            else:
                score = alpha * max(0, p - self.batch_processing[m][k]) + (1 - alpha) * (
                        width * height - w * h - self.batch_area[m][k])
            return -score
        else:
            raise NotImplementedError("Not Implemented")

    def pack_an_item(self, item, score_type='greedy'):
        """
        给定一个item i, 在考虑二维约束等条件下 将其放置到某个已有或者新的批次中
        放置在某个批次中 通过score_func计算，默认分数越高越好
        batches: {machine: {batch: Pattern()}}
        batch_family: {machine: {batch: family}}

        :param item:
        :param score_type:
        :return:
        """
        iid, w, h, p, f = item
        candidates = []
        for m, (mw, mh) in enumerate(self.problem.capacity):  # machine width and height
            points = np.zeros(self.problem.n_var)
            for k in self.batches[m]:
                points[k] = 1
                if f != self.batch_family[m][k]:
                    continue

                pattern = pack_item(item, self.batches[m][k], mw, mh)
                if pattern is not None:  # 可以放得下
                    score = self.score_func(item, m, k, score_type=score_type)
                    candidates.append((score, m, k, pattern))

            # create a new batch
            if can_accommodate(w, h, mw, mh):
                # 找到0~n-1之间不在batches[m]的key中的最小的非负整数 作为 批次号
                new_k = np.where(points == 0)[0][0]

                pattern = pack_item(item, width=mw, height=mh, inplace=True)
                if pattern is not None:
                    score = self.score_func(item, m, new_k, is_new_batch=True, score_type=score_type)
                    candidates.append((score, m, new_k, pattern))
        bs, bm, bk, bp = max(candidates, key=lambda x_: x_[0])  # 最高的分数以及相应的设备批次编号，和对应pattern

        self.add_item_to_batch(item, bm, bk, bp)
        return bm, bk

    def add_item_to_batch(self, item, m, k, pattern):
        w, h, p, f = item[1:]
        if k not in self.batches[m]:  # it's a new batch
            self.match[m][k] = True
            self.batch_family[m][k] = f
            self.batch_processing[m][k] = 0
            self.batch_area[m][k] = 0
            self.ct[m] += self.problem.intercept

        assert k not in self.batches[m] or self.match[m][k], "在非空批次中添加item时 free space必须要匹配"

        self.batches[m][k] = pattern
        self.ct[m] += max(0, p - self.batch_processing[m][k]) + self.problem.slope
        self.batch_processing[m][k] = max(p, self.batch_processing[m][k])
        self.batch_area[m][k] += w * h

        self.makespan = max(self.makespan, self.ct[m])

    def remove_item(self, m, k, item_id):
        """
        从设备m的批次k中移除对应item id
        :param m:
        :param k:
        :param item_id:
        :return:
        """
        i, max_p = -1, 0

        for ind, corner in enumerate(self.batches[m][k].results):
            if corner.id == item_id:
                i = ind
            else:
                max_p = max(max_p, self.problem.items[corner.id][3])
        assert i != -1

        self.batches[m][k].results.pop(i)
        self.ct[m] -= self.batch_processing[m][k] + self.problem.slope

        if len(self.batches[m][k].results) == 0:
            self.match[m].pop(k)
            self.batches[m].pop(k)
            self.batch_processing[m].pop(k)
            self.batch_family[m].pop(k)
            self.ct[m] -= self.problem.intercept
        else:
            self.batch_processing[m][k] = max_p
            self.ct[m] += max_p
            self.match[m][k] = False

        self.makespan = max(self.ct.values())

    def keep_consistency(self):
        for m, bs in self.batches.items():
            width, height = self.problem.capacity[m]
            for k, pattern in bs.items():
                if not self.match[m][k]:  # 布局和动作空间不匹配
                    # 以当前批次内items为输入重新确定其布局
                    items = {item.id: Item(id=item.id, width=item.w, height=item.h)
                             for item in pattern.results}
                    bfb = BestFitPackBin(items, width=width, height=height)
                    results = bfb.packing(batch_limit=1)

                    if len(results[1]) < len(items):  # 如果没有全部放置完，保持原有布局
                        results = pattern.results
                    else:
                        results = results[1]

                    # 重新生成布局
                    pattern = SpaceBased(width, height)
                    for corner in results:
                        pattern.renew_spaces(corner, inplace=True, add_item=True)

                    self.match[m][k] = True
                    self.batches[m][k] = pattern


class MetaHeuristic:
    def __init__(self, items, capacity, *args, **kwargs):
        self.items = items
        self.capacity = capacity

        self.start_time = None
        self.runtime = None
        self.verbose = None

        self.problem = self.algorithm = None

        self.val = None
        self.sol = None

        self.info = None

    def _solve(self):
        pass

    def _finalize(self):
        pass

    def finalize(self):
        self.runtime = time.time() - self.start_time

        self.info = {

        }
        self._finalize()

    def _initialize(self):
        pass

    def initialize(self):
        self.start_time = time.time()

        self._initialize()

    def solve(self):
        self.initialize()

        self._solve()

        self.finalize()


class CollectionManager(set):
    """
    给定一个集合，判断该集合是否在已有的集合内（无顺序要求）
    思想：通过将一个集合转换为一个数存储
    例如：{0,1,3,5} 可以表示为101011,即1+2+8+32 = 43
    """

    def __init__(self, n_bits=30, data=None):
        super(CollectionManager, self).__init__()
        self.n_bits = n_bits  # 最大允许的字节数

        if data is None:
            data = {}
        self.data = data

    def convert(self, elements):
        """
        convert a set of numbers to a number or a tuple
        :param elements:
        :return:
        """
        assert isinstance(elements, Iterable)

        m = max(elements)
        n = m // self.n_bits + 1

        arr = [0] * n
        for ele in elements:
            ind = ele // self.n_bits
            arr[ind] |= 1 << (ele % self.n_bits)
        if n == 1:
            return arr[0]
        return tuple(arr)

    def restore(self, elements):
        if not isinstance(elements, tuple):
            elements = [elements]
        res = []
        for ind, ele in enumerate(elements):
            convert = bin(ele)[:1:-1]
            increment = ind * self.n_bits
            res.extend(i + increment for i, j in enumerate(convert) if j == '1')
        return res

    def add(self, elements, item=None) -> None:
        ele = self.convert(elements)
        super(CollectionManager, self).add(ele)

        if item is not None:
            self.data[ele] = item

    def get_data(self, key):
        ele = self.convert(key)
        return self.data[ele]

    def __iter__(self):
        for ele in super(CollectionManager, self).__iter__():
            yield self.restore(ele)

    def __contains__(self, item):
        ele = self.convert(item)

        return super(CollectionManager, self).__contains__(ele)


class Destroy:
    def __init__(self):
        self.algorithm = None
        self.problem = None

    def do(self, problem, pop, **kwargs):
        for i, individual in enumerate(pop):
            pop[i] = self._do(problem, individual, **kwargs)

        return pop

    @abstractmethod
    def _do(self, problem, X, **kwargs):
        pass


class PBPMLSIncom2DProblem(ElementwiseProblem):
    def __init__(self,
                 items,
                 capacity,
                 intercept,
                 slope):
        n_var = len(items)

        self.n_bits = int(np.ceil(np.log2(n_var)))
        xl = 0
        xu = (capacity.shape[0] - 1) << self.n_bits | (n_var - 1)
        super(PBPMLSIncom2DProblem, self).__init__(n_var=n_var, xl=xl, xu=xu)

        self.items = items
        self.capacity = capacity
        self.intercept = intercept
        self.slope = slope

    def encode(self, m, k):
        return m << self.n_bits | k

    def decode(self, code):
        return code >> self.n_bits, code & (2 ** self.n_bits - 1)

    def calculate_makespan(self, x):
        # X = [x1, x2, x3,..., xn], 设备数为m，则最大可表示为ceil(log2(m))位的二进制数来表示(设备从0开始编号)
        # 同理，每台设备最大批次数n可以表示为ceil(log2(n))未的二进制数
        # 例如， X[j] = 33, 33 = 01 00001 表示在设备1上的第一个批次
        batches = {}
        for item, ele in zip(self.items, x):
            m, k = self.decode(ele)  # 设备编号 批次编号
            batches.setdefault(m, {}).setdefault(k, []).append(item)

        ct = {}
        for m, bs in batches.items():
            ct[m] = 0
            for k, items in bs.items():
                p = 0
                for item in items:
                    p = max(p, item[-2])
                ct[m] += p + self.intercept + self.slope * len(items)
        makespan = max(ct.values())

        return makespan

    def _evaluate(self, x, out, *args, **kwargs):
        out['F'] = self.calculate_makespan(x)


class AdaptiveLargeNeighborhoodTermination(SlidingWindowTermination, TerminationCollection):
    def __init__(self,
                 tol=1e-6,
                 n_last=20,
                 nth_gen=1,
                 n_max_gen=1000,
                 max_time=100,
                 **kwargs) -> None:
        super(AdaptiveLargeNeighborhoodTermination, self).__init__(
            metric_window_size=n_last,
            data_window_size=2,
            min_data_for_metric=2,
            nth_gen=nth_gen,
            n_max_gen=n_max_gen,
            **kwargs)
        super(SlidingWindowTermination, self).__init__(
            MaximumGenerationTermination(n_max_gen),
            TimeBasedTermination(max_time)
        )
        self.tol = tol

    def _do_continue(self, algorithm):
        return super(AdaptiveLargeNeighborhoodTermination, self)._do_continue(algorithm)

    def _store(self, algorithm):
        replaced = np.all(algorithm.pop[0].get('X') == algorithm.off[0].get("X"))
        return replaced, algorithm.opt.get("F").min()

    def _metric(self, data):
        _, last_opt = data[-2]
        replaced, opt = data[-1]
        if not replaced:
            return 0
        if opt < last_opt:
            return last_opt - opt

    def _decide(self, metrics):
        delta_f = to_numpy(metrics)
        return delta_f.max() > self.tol


class AdaptiveLargeNeighborhoodInfill(InfillCriterion):
    def __init__(self, destroy_operators, repair_operators, repair=None):
        super(AdaptiveLargeNeighborhoodInfill, self).__init__(repair)

        self.destroy_operators = destroy_operators
        self.repair_operators = repair_operators
        self.destroy = None  # select and set destroy operator

        self.destroy_ind = self.repair_ind = None

    def select_random_operators(self,
                                destroy_roulette_pro=None,
                                repair_roulette_pro=None):
        destroy_ind = np.random.choice(len(self.destroy_operators), p=destroy_roulette_pro)
        self.destroy = self.destroy_operators[destroy_ind]

        repair_ind = np.random.choice(len(self.repair_operators), p=repair_roulette_pro)
        self.repair = self.repair_operators[repair_ind]

        self.destroy_ind = destroy_ind
        self.repair_ind = repair_ind

    def _do(self, problem, pop, n_offsprings, **kwargs):
        _off = self.destroy.do(problem, pop, **kwargs)

        return _off


class AdaptiveLargeNeighborhoodSearch(LocalSearch):
    def __init__(self,
                 x0=None,
                 sampling=None,
                 search=None,
                 destroy_operators=None,
                 repair_operators=None,
                 **kwargs):
        super(AdaptiveLargeNeighborhoodSearch, self).__init__(x0, sampling, **kwargs)

        self.temperature = kwargs.get("temperature", 100)
        self.beta = kwargs.get("beta", 0.1)
        self.r = kwargs.get("r", 0.1)
        self.sigma1 = kwargs.get("sigma1", 50)
        self.sigma2 = kwargs.get("sigma2", 10)
        self.sigma3 = kwargs.get("sigma3", 35)

        self.x0 = x0
        n_last = kwargs.get("n_last", 20)
        max_time = kwargs.get("max_time", 100)
        self.default_termination = AdaptiveLargeNeighborhoodTermination(
            n_last=n_last,
            max_time=max_time,
        )

        if search is None:
            search = AdaptiveLargeNeighborhoodInfill(
                destroy_operators,
                repair_operators)
        self.search = search

        self.destroy_roulette_pro = np.ones(len(destroy_operators)) / len(destroy_operators)
        self.repair_roulette_pro = np.ones(len(repair_operators)) / len(repair_operators)

        # 自适应机制相关参数
        self.destroy_collect_scores = {}
        self.repair_collect_scores = {}

        self.destroy_invoke_times = {}
        self.repair_invoke_times = {}

    def _initialize_infill(self):
        # calculate the default number of sample points
        if self.n_sample_points == "auto":
            self.n_sample_points = min(self.problem.n_var * 5, self.n_max_sample_points)

        # no initial point is provided - sample in bounds and take the best
        if self.x0 is None:
            if not self.problem.has_bounds():
                raise Exception("Either provide an x0 or a problem with variable bounds!")
            pop = self.sampling.do(self.problem, self.n_sample_points, algorithm=self)
        else:
            pop = pop_from_array_or_individual(self.x0)

        return pop

    def _local_infill(self):
        """
        产生并返回子代
        :return: infill
        """
        self.search.select_random_operators(
            destroy_roulette_pro=self.destroy_roulette_pro,
            repair_roulette_pro=self.repair_roulette_pro
        )
        # 更新被调用次数
        if self.search.destroy_ind not in self.destroy_invoke_times:
            self.destroy_invoke_times[self.search.destroy_ind] = 1
        else:
            self.destroy_invoke_times[self.search.destroy_ind] += 1

        if self.search.repair_ind not in self.repair_invoke_times:
            self.repair_invoke_times[self.search.repair_ind] = 1
        else:
            self.repair_invoke_times[self.search.repair_ind] += 1

        # do the mating using the current population
        pop = self.pop.copy(deep=True)
        pop.set("X", deepcopy(pop.get("X")))

        off = self.search.do(self.problem, pop, 1)

        return off

    def collect_score(self, score):
        if self.search.destroy_ind not in self.destroy_collect_scores:
            self.destroy_collect_scores[self.search.destroy_ind] = score
        else:
            self.destroy_collect_scores[self.search.destroy_ind] += score

        if self.search.repair_ind not in self.repair_collect_scores:
            self.repair_collect_scores[self.search.repair_ind] = score
        else:
            self.repair_collect_scores[self.search.repair_ind] += score

    def _local_advance(self, **kwargs):
        """
        根据接收准侧 设置 self.pop 无需返回
        :param kwargs:
        :return:
        """
        if is_better(self.off[0], self.pop[0]):  # 当前代获得更好的解
            self.pop = self.off
            if is_better(self.off[0], self.opt[0]):  # 获得更好的全局最优解
                self.collect_score(self.sigma1)
                self._set_optimum()
            else:
                self.collect_score(self.sigma2)
        else:
            delta = self.off[0].get("F") - self.pop[0].get("F")

            # 当前代未获得更好的解，但被接受了
            if np.random.random() <= np.exp(-delta[0] / self.temperature):
                self.pop = self.off
                self.collect_score(self.sigma3)

    def _set_optimum(self):
        if self.opt is None or is_better(self.pop[0], self.opt[0]):
            self.opt = deepcopy(self.pop)

    def _post_advance(self):
        super(AdaptiveLargeNeighborhoodSearch, self)._post_advance()

        self.temperature *= self.beta

        if self.n_gen % 50 == 0:
            for i, pro in enumerate(self.destroy_roulette_pro):
                try:
                    self.destroy_roulette_pro[i] = (1 - self.r) * pro + self.r * \
                                                   self.destroy_collect_scores[i] / self.destroy_invoke_times[i]
                except KeyError:
                    self.destroy_roulette_pro[i] = 0
            self.destroy_roulette_pro /= self.destroy_roulette_pro.sum()

            for i, pro in enumerate(self.repair_roulette_pro):
                try:
                    self.repair_roulette_pro[i] = (1 - self.r) * pro + self.r * \
                                                  self.repair_collect_scores[i] / self.repair_invoke_times[i]
                except KeyError:
                    self.repair_roulette_pro[i] = 0
            self.repair_roulette_pro /= self.repair_roulette_pro.sum()

            # 重置记录参数
            self.destroy_invoke_times = {}
            self.destroy_collect_scores = {}
            self.repair_invoke_times = {}
            self.repair_collect_scores = {}

    def _finalize(self):
        # todo post-optimization
        pass


class PBPMLSIncomSampling(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        algorithm = kwargs['algorithm']
        # 第一阶段：构建初始可行解

        schedule = Schedule(problem)
        for item in sorted(problem.items, key=lambda x: x[-2], reverse=True):
            schedule.pack_an_item(item)
            algorithm.init_schedule = schedule

        # 第二阶段 初始解编码
        # X = [x1, x2, x3,..., xn], 设备数为m，则最大可表示为ceil(log2(m))位的二进制数来表示(设备从0开始编号)
        # 同理，每台设备最大批次数n可以表示为ceil(log2(n))未的二进制数
        # 例如， X[j] = 33, 33 = 01 00001 表示在设备1上的第一个批次
        X = np.zeros((1, len(problem.items)), dtype=np.int64)
        for m, bs in schedule.batches.items():
            for k, b in bs.items():
                for corner in b.results:
                    X[0, corner.id] = problem.encode(m, k)
        return X


class Removal(Destroy, ABC):
    def __init__(self):
        super(Removal, self).__init__()

    @abstractmethod
    def get_del_item_index(self, problem, individual, **kwargs):
        pass

    @staticmethod
    def update_schedule(problem, individual, del_item_ind):
        """
        更新algorithm内的相关参数
        :param problem:
        :param individual:
        :param del_item_ind:
        :return:
        """
        X = individual.get("X")
        schedule = individual.get("schedule")

        for index in del_item_ind:
            m, k = problem.decode(X[index])
            schedule.remove_item(m, k, item_id=index)
        X[del_item_ind] = -1

    def _do(self,
            problem,
            individual,
            **kwargs):
        # 要删除的item 在 X中的索引

        del_item_ind = self.get_del_item_index(problem, individual, **kwargs)
        self.update_schedule(problem, individual, del_item_ind)

        return individual


class RandomPartRemoval(Removal):
    def __init__(self):
        super(RandomPartRemoval, self).__init__()

    def get_del_item_index(self, problem, individual, **kwargs):
        removal_number = min(15, int(np.random.uniform(0.1, 0.2) * problem.n_var))
        return np.random.choice(removal_number, size=removal_number, replace=False)


class WorstPartRemoval(Removal):
    """
    worst part指的是 移除该part目标减少差值最大的
    """

    def __init__(self):
        super(WorstPartRemoval, self).__init__()

    def get_del_item_index(self, problem, individual, **kwargs):
        X = individual.get("X")
        schedule = individual.get("schedule")
        candidates = []
        for item_id, ele in enumerate(X):
            m, k = problem.decode(ele)

            if schedule.ct[m] != schedule.makespan:
                continue

            # 设备m上移除该part之后的最大完成时间
            max_p = 0
            for ind, corner in enumerate(schedule.batches[m][k].results):
                if corner.id != item_id:
                    max_p = max(max_p, problem.items[corner.id][3])
            ct = schedule.ct[m] - schedule.batch_processing[m][k] - problem.slope + max_p
            if len(schedule.batches[m][k].results) == 1:
                ct -= problem.intercept
            diff = schedule.makespan - ct
            candidates.append((item_id, diff))

        min_item_id = min(candidates, key=lambda x_: x_[1])[0]
        return min_item_id,


class RandomBatchRemoval(Removal):
    def __init__(self):
        super(RandomBatchRemoval, self).__init__()

    def get_del_item_index(self, problem, individual, **kwargs):
        X = individual.get("X")
        batch = np.random.choice(X)

        return np.where(X == batch)[0]


class ProcessingVarianceBatchRemoval(Removal):
    def __init__(self):
        super(ProcessingVarianceBatchRemoval, self).__init__()

    def get_del_item_index(self, problem, individual, **kwargs):
        schedule = individual.get("schedule")
        X = individual.get("X")

        candidates = []
        for m, bs in schedule.batches.items():
            for k, pattern in bs.items():
                ps = [problem.items[cor.id][3] for cor in pattern.results]
                candidates.append((m, k, np.var(ps)))
        m, k = max(candidates, key=lambda x_: x_[2])[:2]
        batch = problem.encode(m, k)
        return np.where(X == batch)[0]


class MinimalAreaUtilizationBatchRemoval(Removal):
    def __init__(self):
        super(MinimalAreaUtilizationBatchRemoval, self).__init__()

    def get_del_item_index(self, problem, individual, **kwargs):
        schedule = individual.get("schedule")
        X = individual.get("X")

        candidates = []
        for m, bs in schedule.batches.items():
            machine_area = problem.capacity[m][0] * problem.capacity[m][1]
            for k, pattern in bs.items():
                area = sum(problem.items[cor.id][1] * problem.items[cor.id][2]
                           for cor in pattern.results)
                candidates.append((m, k, area / machine_area))
        m, k = min(candidates, key=lambda x_: x_[2])[:2]
        batch = problem.encode(m, k)
        return np.where(X == batch)[0]


class ScheduleRepair(Repair, ABC):
    def __init__(self):
        super(ScheduleRepair, self).__init__()

    @abstractmethod
    def select_batch(self, individual, problem, j, **kwargs):
        """

        :param individual:
        :param problem:
        :param j:
        :param kwargs:
        :return: 返回设备和批次编号
        """
        pass

    def repair_schedule(self, problem, individual, **kwargs):
        """

        :param problem:
        :param individual:
        :param kwargs:
        :return:
        """
        X = individual.get("X")
        schedule = individual.get("schedule")
        schedule.keep_consistency()  # 保持free space一致性

        for j in np.where(X == -1)[0]:
            m, k = self.select_batch(individual, problem, j, **kwargs)  # 返回设备和批次编号
            X[j] = m << problem.n_bits | k

        return individual

    def _do(self, problem,
            pop,
            **kwargs):

        for i, individual in enumerate(pop):
            pop[i] = self.repair_schedule(problem, individual, **kwargs)

        return pop


class MaximalScoreRepair(ScheduleRepair):
    def __init__(self):
        super(MaximalScoreRepair, self).__init__()

    def select_batch(self, individual, problem, j, **kwargs):
        """
        选择 一个批次，同时更新相关的参数 Problem中的batches等
        :param individual:
        :param problem:
        :param j:
        :param kwargs:
        :return: 设备编号m及批次编号k
        """

        schedule = individual.get("schedule")

        m, k = schedule.pack_an_item(problem.items[j],
                                     score_type='rule_based')

        return m, k


class MinimalIncrementRepair(ScheduleRepair):
    def __init__(self):
        super(MinimalIncrementRepair, self).__init__()

    def select_batch(self, individual, problem, j, **kwargs):
        schedule = individual.get("schedule")
        m, k = schedule.pack_an_item(problem.items[j],
                                     score_type='greedy')
        return m, k


class ALNS(AdaptiveLargeNeighborhoodSearch):
    def __init__(self,
                 x0=None,
                 sampling=PBPMLSIncomSampling(),
                 destroy_operators=None,
                 repair_operators=None,
                 **kwargs):

        if destroy_operators is None:
            destroy_operators = (RandomBatchRemoval(), WorstPartRemoval(), RandomPartRemoval(),
                                 ProcessingVarianceBatchRemoval(), MinimalAreaUtilizationBatchRemoval())
        self.destroy_operators = {ind: op for ind, op in enumerate(destroy_operators)}

        if repair_operators is None:
            repair_operators = (MinimalIncrementRepair(), MaximalScoreRepair())
        self.repair_operators = {ind: op for ind, op in enumerate(repair_operators)}

        super(ALNS, self).__init__(x0=x0,
                                   sampling=sampling,
                                   destroy_operators=destroy_operators,
                                   repair_operators=repair_operators,
                                   **kwargs)
        self.init_schedule = None

        self.val = None
        self.sol = None

        self.machine_patterns = None

    def _setup(self, problem, x0=None, **kwargs):
        super(AdaptiveLargeNeighborhoodSearch, self)._setup(problem, x0=None, **kwargs)

        self.evaluator.skip_already_evaluated = False
        self.machine_patterns = {m: CollectionManager() for m in range(problem.capacity.shape[0])}

    def _local_infill(self):
        off = super(ALNS, self)._local_infill()

        self.add_patterns(off[0].get("schedule"))
        return off

    def add_patterns(self, schedule):
        for m, patterns in schedule.batches.items():
            for k, pattern in patterns.items():
                items_id = [corner.id for corner in pattern.results]
                self.machine_patterns[m].add(items_id, item=pattern.results)

    def _initialize_advance(self, infills=None, **kwargs):
        super(ALNS, self)._initialize_advance(infills=infills, **kwargs)
        self.pop[0].set("schedule", self.init_schedule)

        self.add_patterns(self.init_schedule)

    def _finalize(self):
        super(ALNS, self)._finalize()

        schedule = self.opt[0].get("schedule")
        self.val = schedule.makespan
        self.sol = schedule.batches


class ALNSPBPMLSIncom2D(MetaHeuristic):
    def __init__(self, items, capacity, slope, intercept, *args, **kwargs):
        super(ALNSPBPMLSIncom2D, self).__init__(items, capacity, *args, **kwargs)

        self.intercept, self.slope = intercept, slope
        self.res = None

        self.machine_patterns = None

        # 转换输入
        # 1. problem setting
        items = np.array([list(item._asdict().values()) for j, item in self.items.items()])
        capacity = np.array(self.capacity)
        self.problem = PBPMLSIncom2DProblem(
            items=items,
            capacity=capacity,
            intercept=self.intercept,
            slope=self.slope)

        # 2. infill setting
        self.algorithm = ALNS(
            **kwargs)

    def _solve(self):
        self.res = minimize(
            self.problem,
            self.algorithm,
            seed=1,
            # verbose=True,
            verbose=False
        )
        self.machine_patterns = self.res.algorithm.machine_patterns

    def _finalize(self):
        self.val = self.res.algorithm.val
        self.sol = self.res.algorithm.sol
