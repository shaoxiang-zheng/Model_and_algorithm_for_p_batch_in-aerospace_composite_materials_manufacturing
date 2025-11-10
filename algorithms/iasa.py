import random
import time
from algorithms.alns import ALNSPBPMLSIncom2D
from algorithms.bpp2d import BestFitPackBin
from models import Model1DPlus
from algorithms.pack_item import can_accommodate, SpaceBased, Corner
import gurobipy as gp
from gurobipy import GRB, quicksum, tuplelist
from abc import ABC, abstractmethod
import os
from collections import namedtuple

INF = float("inf")
INTEGER_TOL = 1e-4


def is_num(num):
    return isinstance(num, int) or isinstance(num, float)


class BasicModel(ABC):
    """
    basic model
    :param name: name of the model
    """

    def __init__(self, name, *args, **kwargs):
        self.name = name
        self.model = None

        # model-solving-related parameters
        self.OutputFlag = kwargs.get("OutputFlag", False)  # whether input solving process in console
        self.TimeLimit = kwargs.get("TimeLimit", INF)  # time limit of the model
        self.Threads = kwargs.get("Threads", os.cpu_count())  # utilized number of cpu

        # model-preprocessing
        # whether invoke the procedure to provide an initial solution for the model
        self.InitSolFlag = kwargs.get('initSolFlag', False)
        self.relaxed = kwargs.get("relaxed", False)
        self.bound = kwargs.get("bound", None)  # the best incumbent bound
        self.using_callback = kwargs.get("using_callback", False)

        # model solving status
        self.Runtime = 0
        self.objVal = None  # objective value for the model
        self.Status = None
        self.Gap = None
        self.sol = None

        # parameters controlling output after finishing the solving
        self.OutputSolFlag = kwargs.get('OutputSolFlag', False)
        self.verbose = kwargs.get("verbose", False)

        self.start_time = None

    def __getattr__(self, item):
        """
        访问不存在的属性时调用
        :param item:
        :return:
        """
        return getattr(self.model, item)

    # Gurobi API
    def Model(self):
        if isinstance(self.name, str) and self.name != '':
            return gp.Model(self.name)
        return gp.Model()

    def addVar(self, lb=0.0, ub=GRB.INFINITY, obj=0.0, vtype=GRB.CONTINUOUS, name="", column=None):
        return self.model.addVar(lb=lb, ub=ub, obj=obj, vtype=vtype, name=name, column=column)

    def addVars(self, *indexes, lb=0.0, ub=GRB.INFINITY, obj=0.0, vtype=GRB.CONTINUOUS, name=""):
        return self.model.addVars(*indexes, lb=lb, ub=ub, obj=obj, vtype=vtype, name=name)

    def getVars(self):
        return self.model.getVars()

    def getVarByName(self, name):
        return self.model.getVarByName(name)

    def addConstr(self, tc, name=''):
        return self.model.addConstr(tc, name)

    def addConstrs(self, constrs, name=''):
        return self.model.addConstrs(constrs, name=name)

    def getConstrs(self):
        return self.model.getConstrs()

    def getConstrByName(self, name):
        return self.model.getConstrByName(name)

    def getObjective(self):
        return self.model.getObjective()

    def update(self):
        self.model.update()

    def getAttr(self, *args):
        return self.model.getAttr(*args)

    def setAttr(self, *args):
        self.model.setAttr(*args)

    def write(self, name=''):
        if name == '':
            self.model.write(self.__class__.__name__ + '.lp')
        else:
            self.model.write(name)

    def setParam(self, param, val):
        # if val != self.model.getParam(param):
        self.model.setParam(param, val)

    def set(self, attr, val):
        setattr(self.model, attr, val)

    def setObjective(self, expression, sense=None):
        return self.model.setObjective(expression, sense)

    def _optimize(self, callback=None):
        def my_callback(model, where, *args, **kwargs):
            self.callback(model, where, *args, **kwargs)

        if callable(callback):
            self.model.optimize(callback)
        else:
            if self.using_callback:
                self.model.optimize(my_callback)
            else:
                self.model.optimize()

    def cbGetSolution(self, var):
        return self.model.cbGetSolution(var)

    def cbLazy(self, expr):
        return self.model.cbLazy(expr)

    # self-define model parameters
    def init_model_params(self, *args, **kwargs):
        self.setParam("Threads", self.Threads)
        self.model.Params.OutputFlag = self.OutputFlag
        self.model.Params.TimeLimit = self.TimeLimit

        self._init_model_params(*args, **kwargs)

    def _init_model_params(*args, **kwargs):
        pass

    # self-define model solving process
    def set_bound(self, bound):
        """
        a bound is provided to early terminate the Gurobi solving process
        lower bound for minimization problem and upper bound for maximization problem
        :param bound:
        :return:
        """
        self.bound = bound

    def set_init_sol(self, *args, **kwargs):
        """
        this function is achieved by invoking an algorithm to provide an initial (partial) solution for the model
        :return:
        """
        pass

    def _output_sol(self, *args, **kwargs):
        pass

    def output_sol(self, *args, **kwargs):
        """
        after finishing solving process, output the solution if at least one feasible solution exists
        :return:
        """
        if self.verbose:
            print(f"solve model {self.__class__.__name__} in "
                  f"{self.Runtime}s with obj={self.objVal} in status: {self.Status}")
        self._output_sol(*args, **kwargs)

    def _finalize(self, *args, **kwargs):
        pass

    def finalize(self, *args, **kwargs):
        self.Runtime = time.time() - self.start_time

        if self.model.SolCount > 0:
            self.objVal = self.model.objVal
        # if self.Status != GRB.OPTIMAL:  # 仅在callback中赋OPTIMAL
        self.Status = self.model.Status

        if hasattr(self.model, "MIPGap"):
            self.Gap = self.model.MIPGap

        self.convert_sol(*args, **kwargs)
        if self.OutputSolFlag:
            self.output_sol(*args, **kwargs)

        self._finalize(*args, **kwargs)

    def convert_sol(self, *args, **kwargs):
        pass

    def _callback(self, model, where, *args, **kwargs):
        pass

    def callback(self, model, where, *args, **kwargs):
        bound = self.bound
        if where == GRB.Callback.MIPSOL:  # when new MIP solution is found
            if is_num(bound) and abs(model.cbGet(GRB.Callback.MIPSOL_OBJBST) - bound) <= INTEGER_TOL:
                self.Status = GRB.OPTIMAL
                model.terminate()

            self._callback(model, where, *args, **kwargs)

    def init_params(self, *args, **kwargs):
        """
        initialize the necessary parameters for model, e.g., the variable index
        :return:
        """
        pass

    @abstractmethod
    def set_vars(self):
        pass

    @abstractmethod
    def set_constrs(self):
        pass

    @abstractmethod
    def set_obj(self):
        pass

    def _build_model(self, *args, **kwargs):
        self.set_vars()
        self.set_constrs()
        self.set_obj()

    def build_model(self, *args, **kwargs):
        self.init_params(*args, **kwargs)  # initialize necessary parameters

        self.model = self.Model()
        self._build_model(*args, **kwargs)

    def init_model(self, *args, **kwargs):
        # build model
        if self.model is None:
            self.build_model(*args, **kwargs)
        else:
            self.update()
            if self.model.NumConstrs == 0:
                self.build_model(*args, **kwargs)

        if self.relaxed:
            self.update()
            for v in self.getVars():
                v.vtype = GRB.CONTINUOUS

        if self.InitSolFlag:
            self.set_init_sol(*args, **kwargs)

        self.init_model_params()

    def optimize(self, *args, **kwargs):
        self.start_time = time.time()

        callback = kwargs.get("callback", None)
        # preprocessing for model
        self.init_model(*args, **kwargs)

        # optimize the model
        self._optimize(callback=callback)

        # post-preprocessing
        self.finalize(*args, **kwargs)


class BPModel(BasicModel):
    """
    basic model for Bin Packing Problem (BPP)
    :param items: list of items: Dict[int, Item] Item(id width,...)
    :param capacity: int (for bin packing problem) or tuple (for variable-sized bin packing problem)
    """

    def __init__(self, items: dict, capacity, name='', *args, **kwargs):
        super(BPModel, self).__init__(name, *args, **kwargs)
        self.items = items
        self.capacity = capacity

        self.J = None
        self.size = None

    def get_batches_num(self, **kwargs):
        return len(self.items)

    def convert_sol(self, *args, **kwargs):
        sol = {}
        if self.Status != GRB.Status.INFEASIBLE and self.model.SolCount > 0:
            for v in self.getVars():
                if v.x >= INTEGER_TOL:
                    sol[v.varName] = v.x
            self.sol = sol

    def _output_sol(self, *args, **kwargs):
        pass

    def init_index(self, *args, **kwargs):
        self.J = tuple(i for i in self.items.keys())

        self._init_index(*args, **kwargs)

    def _init_index(self, *args, **kwargs):
        pass

    def _init_params(self, *args, **kwargs):
        pass

    def init_params(self, *args, **kwargs):
        self._init_params(*args, **kwargs)

        self.init_index(*args, **kwargs)


class LocalSearchModel(BPModel):
    def __init__(self, sol, items, capacity, slope, intercept, name='', *args, **kwargs):
        super(LocalSearchModel, self).__init__(items, capacity, name, *args, **kwargs)
        self.pattern = sol  # {bin_id: [Corner(id x y w h),...],...}
        self.slope = slope
        self.intercept = intercept

        self.func = kwargs.get("setup_func", None)

    def initialize_theta(self):
        self.theta = gp.tupledict([((item.id, k), 1)
                                   for k, items_in_bin in self.pattern.items() for item in items_in_bin])

    def initialize_space_parameters(self):
        self.free_spaces = {}  # (k, space_id) -> Space
        self.alpha = {1: [], 2: [], 3: [], 4: []}

        # 以下 space_id 表示 元组(k, space_id)
        self.E = []  # 存储所有free spaces的id
        self.E_o = {}  # 存储 {item_id: [space_id,...]}
        self.E_n = {}  # 存储 {item_id: [space_id,...]}
        self.spaces_in_bin = {}  # 存储 {bin_id: [space_id,...]}

    def traverse_patterns(self):
        width, height = self.capacity
        for k, corners in self.pattern.items():
            layout = SpaceBased(width, height, spaces=[(0, 0, width, height)])
            for corner in sorted(corners, key=lambda x: (x.x, x.y)):
                layout.renew_spaces(corner, inplace=True)
            yield k, layout

    def get_space_id(self, batch_id, i):
        return batch_id, i

    def get_overlap_space(self, batch_id, i, j):
        return batch_id, i, j

    def family_compatible(self, item, pattern):
        return True

    def _init_params(self, *args, **kwargs):
        self.w = {item_id: item[0] for item_id, item in self.items.items()}  # 工件width
        self.h = {item_id: item[1] for item_id, item in self.items.items()}  # 工件height
        self.p = {item_id: item[2] for item_id, item in self.items.items()}  # 工件processing time

        # θ_jk = 1 if item j is in batch k in the current solution, 0 otherwise
        self.initialize_theta()

        self.initialize_space_parameters()

        for batch_id, layout in self.traverse_patterns():
            self.spaces_in_bin[batch_id] = []
            for i, sp in enumerate(layout.spaces):
                space_id = self.get_space_id(batch_id, i)
                self.free_spaces[space_id] = sp
                self.E.append(space_id)
                self.spaces_in_bin[batch_id].append(space_id)

                spx, spy, spw, sph = sp
                for item_id, item in self.items.items():
                    if not self.family_compatible(item, layout):
                        continue
                    if item[0] <= spw and item[1] <= sph:
                        self.E_o.setdefault(item_id, []).append(space_id)
                    if item[0] <= sph and item[1] <= spw:
                        self.E_n.setdefault(item_id, []).append(space_id)

                for j, _sp in enumerate(layout.spaces):  # 再次遍历所有箱子中零件以判断是否存在overlap
                    if i == j:
                        continue
                    _spx, _spy, _spw, _sph = _sp

                    overlap_space_id = self.get_overlap_space(batch_id, i, j)

                    # 四种重叠的情景
                    if spx < _spx and spy > _spy:
                        if spx + spw > _spx and _spy + _sph > spy:
                            self.alpha[1].append(overlap_space_id)
                    elif spx < _spx and spy < _spy:
                        if spx + spw > _spx and spy + sph > _spy:
                            self.alpha[2].append(overlap_space_id)
                    elif spx == _spx and spy >= _spy:
                        if _spy + _sph > spy:
                            self.alpha[3].append(overlap_space_id)
                    elif spx < _spx and spy == _spy:
                        if spx + spw > _spx:
                            self.alpha[4].append(overlap_space_id)

        for scenario in range(1, 5):
            self.alpha[scenario] = tuplelist(self.alpha[scenario])

    def _init_index(self, *args, **kwargs):
        self.B = tuple(self.pattern.keys())  # 箱子索引
        self.u_index = tuplelist([(j, k) for j in self.J for k in self.B])

        self.E = tuple(self.E)
        self.f_o_index = tuplelist([(j, k, i) for j in self.J for k, i in self.E_o.get(j, [])])
        self.f_n_index = tuplelist([(j, k, i) for j in self.J for k, i in self.E_n.get(j, [])])

        self.bid_index = self.alpha[1] + self.alpha[2]

        self.b_index = [(k, j, i) for k, i, j in self.alpha[1]] + self.alpha[2]

    def set_vars(self):
        self.update()

        # batch 的标准加工时间
        self.q = self.addVars(self.B, vtype=GRB.CONTINUOUS, name="q")
        # batch k的工件总面积
        self.area = self.addVars(self.B, vtype=GRB.CONTINUOUS, name="area")
        # 经过搜索之，u[j,k]表示工件j是否在batch k
        self.u = self.addVars(self.u_index, vtype=GRB.BINARY, name="u")
        # f_o[j,k,i]=1表示工件j被分配到了batch k的第i个free space, 且工件没有旋转
        self.f_o = self.addVars(self.f_o_index, vtype=GRB.BINARY, name="f_o")
        self.f_n = self.addVars(self.f_n_index, vtype=GRB.BINARY, name="f_n")
        # ow, oh: free space (k, i)中被占据的宽度和高度
        self.ow = self.addVars(self.E, vtype=GRB.CONTINUOUS, name="w")
        self.oh = self.addVars(self.E, vtype=GRB.CONTINUOUS, name="h")
        # l: 如果两个space e和e'中有工件，则e中工件在e'中工件左侧(case 1,2)
        # b: 如果两个space e和e'中有工件，则e'中工件在e中工件下侧(case 1)或者e中工件在e'中下侧(case 2)
        self.l = self.addVars(self.bid_index, vtype=GRB.BINARY, name="l")
        self.b = self.addVars(self.b_index, vtype=GRB.BINARY, name="b")

    def set_constrs(self):
        # 1.每个free space 至多放一个item
        self.addConstrs((self.f_o.sum('*', k, i) + self.f_n.sum('*', k, i) <= 1 for k, i in self.E))
        # 2.每个item至多选择一个free space
        self.addConstrs((self.f_o.sum(j, '*', '*') + self.f_n.sum(j, '*', '*') <= 1 for j in self.J))
        # 3.定义每个free space被占据的宽度
        self.addConstrs((quicksum(self.w[j] * self.f_o[j, k, i] for j, _, _ in self.f_o_index.select(
            '*', k, i)) + quicksum(self.h[j] * self.f_n[j, k, i] for j, _, _ in self.f_n_index.select(
            '*', k, i)) <= self.ow[k, i] for k, i in self.E))
        # 4.定义每个free space被占据的高度
        self.addConstrs((quicksum(self.h[j] * self.f_o[j, k, i] for j, _, _ in self.f_o_index.select(
            '*', k, i)) + quicksum(self.w[j] * self.f_n[j, k, i] for j, _, _ in self.f_n_index.select(
            '*', k, i)) <= self.oh[k, i] for k, i in self.E))
        # 5.定义在第一种和第二种情景下覆盖的横向关系
        # xe + owe <= xe' + We(1 - l(e, e'))
        self.addConstrs(
            (self.free_spaces[k, i][0] + self.ow[k, i] <= self.free_spaces[k, j][0] + self.free_spaces[k, i][2] * (
                    1 - self.l[k, i, j]) for k, i, j in self.bid_index))
        # 6.定义第一种覆盖情景下纵向关系
        # ye' + ohe' <= y[e] + He'(1-b(e',e))
        self.addConstrs((
            self.free_spaces[k, j][1] + self.oh[k, j] <= self.free_spaces[k, i][1] + self.free_spaces[k, j][3] * (
                    1 - self.b[k, j, i]) for k, i, j in self.alpha[1]))

        # 7.定义第二种覆盖情景下纵向关系
        # ye + ohe <= ye'+He(1-b(e,e'))
        self.addConstrs((
            self.free_spaces[k, i][1] + self.oh[k, i] <= self.free_spaces[k, j][1] + self.free_spaces[k, i][3] * (
                    1 - self.b[k, i, j]) for k, i, j in self.alpha[2]))

        # 8.定义第三种情景下纵向关系
        self.addConstrs((self.oh[k, j] + (self.free_spaces[k, j][1] + self.free_spaces[
            k, j][3] - self.free_spaces[k, i][1]) * (self.f_o.sum('*', k, i) + self.f_n.sum(
            '*', k, i)) <= self.free_spaces[k, j][3] for k, i, j in self.alpha[3]))
        # 9.定义第四种情景下横向向关系
        self.addConstrs((self.ow[k, i] + (self.free_spaces[k, i][0] + self.free_spaces[k, i][2] - self.free_spaces[
            k, j][0]) * (self.f_o.sum('*', k, j) + self.f_n.sum('*', k, j)) <= self.free_spaces[
                             k, i][2] for k, i, j in self.alpha[4]))

        # 10.定义第一种情景下相对关系
        self.addConstrs((self.l[k, i, j] + self.b[k, j, i] >= 1 for k, i, j in self.alpha[1]))

        # 11.定义第二种情景下相对关系
        self.addConstrs((self.l[k, i, j] + self.b[k, i, j] >= 1 for k, i, j in self.alpha[2]))

        # 12.定义对于移动到free space -> e in E_k 的item j,其对应u_jk=1
        self.addConstrs(
            (self.u[j, k] >= self.f_o.sum(j, k, '*') + self.f_n.sum(j, k, '*') for j in self.J for k in self.B))
        # 13.没有移动的item j属于bin k，则u_jk=1
        self.addConstrs(
            (self.u[j, k] >= self.theta.get((j, k), 0) * (1 - self.f_o.sum(j, '*', '*') - self.f_n.sum(
                j, '*', '*')) for j in self.J for k in self.B))
        # 14. 定义bin normal processing time
        self.addConstrs((self.q[k] >= self.p[j] * self.u[j, k] for j, k in self.u_index))

        # 15. 定义面积
        self.addConstrs((self.area[k] >= quicksum(
            self.u[j, k] * self.w[j] * self.h[j] for j in self.J) for k in self.B))

    def set_obj(self):
        # 获得分段函数所有转折点
        func = self.func
        ptu, ptf = func.get_endpoints()

        self.setObjective(self.q.sum() +
                          self.intercept * len(self.B) + self.slope * len(self.J))
        for k in self.B:
            self.model.setPWLObj(self.area[k], ptu, ptf)


class ParallelMachineLocalSearch(LocalSearchModel):
    def __init__(self, sol, mu, items, capacity, slope, intercept, name='', *args, **kwargs):
        super(ParallelMachineLocalSearch, self).__init__(
            sol, items, capacity, slope, intercept, name=name, *args, **kwargs)

        self.mu = mu

    def initialize_theta(self):
        self.theta = {}
        for (m, k), pattern in self.traverse_patterns():
            for corner in pattern.results:
                self.theta[corner.id, m, k] = 1

    def traverse_patterns(self):
        for m, batches in self.pattern.items():
            for k, pattern in batches.items():
                yield (m, k), pattern

    def get_space_id(self, batch_id, i):
        m, k = batch_id
        return m, k, i

    def get_overlap_space(self, batch_id, i, j):
        m, k = batch_id
        return m, k, i, j

    def family_compatible(self, item, pattern):
        if len(pattern.results) == 0:
            return True

        f = self.items[pattern.results[0].id][3]
        # return f == item.f
        return f == item[3]

    def _init_index(self, *args, **kwargs):
        self.M = tuple(m for m in self.pattern.keys())

        self.B = tuple((m, k) for (m, k), _ in self.traverse_patterns())  # 箱子索引
        self.u_index = tuplelist([(j, m, k) for j in self.J for m, k in self.B])

        self.E = tuple(self.E)
        self.f_o_index = tuplelist([(j, m, k, i) for j in self.J for m, k, i in self.E_o.get(j, [])])
        self.f_n_index = tuplelist([(j, m, k, i) for j in self.J for m, k, i in self.E_n.get(j, [])])

        self.bid_index = self.alpha[1] + self.alpha[2]

        self.b_index = [(m, k, j, i) for m, k, i, j in self.alpha[1]] + self.alpha[2]

    def set_vars(self):
        super(ParallelMachineLocalSearch, self).set_vars()

        self.v = self.addVars(self.B, vtype=GRB.BINARY, name="v")

    def set_constrs(self):
        # 1.每个free space 至多放一个item
        self.addConstrs((self.f_o.sum('*', m, k, i) + self.f_n.sum('*', m, k, i) <= 1 for m, k, i in self.E))
        # 2.每个item至多选择一个free space
        self.addConstrs((self.f_o.sum(j, '*', '*', '*') + self.f_n.sum(j, '*', '*', '*') <= 1 for j in self.J))
        # 3.定义每个free space被占据的宽度
        self.addConstrs((quicksum(
            self.w[j] * self.f_o[j, m, k, i] for j, _, _, _ in self.f_o_index.select('*', m, k, i)) + quicksum(
            self.h[j] * self.f_n[j, m, k, i] for j, _, _, _ in self.f_n_index.select('*', m, k, i)) <= self.ow[m, k, i]
                         for m, k, i in self.E))
        # 4.定义每个free space被占据的高度
        self.addConstrs((quicksum(
            self.h[j] * self.f_o[j, m, k, i] for j, _, _, _ in self.f_o_index.select('*', m, k, i)) + quicksum(
            self.w[j] * self.f_n[j, m, k, i] for j, _, _, _ in self.f_n_index.select('*', m, k, i)) <= self.oh[m, k, i]
                         for m, k, i in self.E))
        # 5.定义在第一种和第二种情景下覆盖的横向关系
        # xe + owe <= xe' + We(1 - l(e, e'))
        self.addConstrs(
            (self.free_spaces[m, k, i][0] + self.ow[m, k, i] <= self.free_spaces[m, k, j][0] + self.free_spaces[
                m, k, i][2] * (1 - self.l[m, k, i, j]) for m, k, i, j in self.bid_index))
        # 6.定义第一种覆盖情景下纵向关系
        # ye' + ohe' <= y[e] + He'(1-b(e',e))
        self.addConstrs((
            self.free_spaces[m, k, j][1] + self.oh[m, k, j] <= self.free_spaces[m, k, i][1] + self.free_spaces[
                m, k, j][3] * (1 - self.b[m, k, j, i]) for m, k, i, j in self.alpha[1]))

        # 7.定义第二种覆盖情景下纵向关系
        # ye + ohe <= ye'+He(1-b(e,e'))
        self.addConstrs((
            self.free_spaces[m, k, i][1] + self.oh[m, k, i] <= self.free_spaces[m, k, j][1] + self.free_spaces[
                m, k, i][3] * (1 - self.b[m, k, i, j]) for m, k, i, j in self.alpha[2]))

        # 8.定义第三种情景下纵向关系
        self.addConstrs((self.oh[m, k, j] + (
                self.free_spaces[m, k, j][1] + self.free_spaces[m, k, j][3] - self.free_spaces[m, k, i][1]) * (
                                 self.f_o.sum('*', m, k, i) + self.f_n.sum('*', m, k, i)) <=
                         self.free_spaces[m, k, j][3] for m, k, i, j in self.alpha[3]))
        # 9.定义第四种情景下横向向关系
        self.addConstrs((self.ow[m, k, i] + (self.free_spaces[m, k, i][0] + self.free_spaces[
            m, k, i][2] - self.free_spaces[m, k, j][0]) * (self.f_o.sum('*', m, k, j) + self.f_n.sum('*', m, k, j)) <=
                         self.free_spaces[m, k, i][2] for m, k, i, j in self.alpha[4]))

        # 10.定义第一种情景下相对关系
        self.addConstrs((self.l[m, k, i, j] + self.b[m, k, j, i] >= 1 for m, k, i, j in self.alpha[1]))

        # 11.定义第二种情景下相对关系
        self.addConstrs((self.l[m, k, i, j] + self.b[m, k, i, j] >= 1 for m, k, i, j in self.alpha[2]))

        # 12.定义对于移动到free space -> e in E_k 的item j,其对应u_jk=1
        self.addConstrs(
            (self.u[j, m, k] >= self.f_o.sum(j, m, k, '*') + self.f_n.sum(j, m, k, '*') for j in self.J for m, k in
             self.B))
        # 13.没有移动的item j属于bin k，则u_jk=1
        self.addConstrs(
            (self.u[j, m, k] >= self.theta.get((j, m, k), 0) * (1 - self.f_o.sum(j, '*', '*', '*') - self.f_n.sum(
                j, '*', '*', '*')) for j in self.J for m, k in self.B))
        # 14. 定义bin normal processing time
        self.addConstrs((self.q[m, k] >= self.p[j] * self.u[j, m, k] for j, m, k in self.u_index))

        # 15. determine whether a batch is used or not
        self.addConstrs((self.u[j, m, k] <= self.v[m, k] for j, m, k in self.u_index))

        self.addConstrs(
            (self.q.sum(m, '*') +
             self.intercept * self.v.sum(m, '*') +
             self.slope * self.u.sum('*', m, '*') <= self.mu
             for m in self.M))

    def set_obj(self):
        self.setObjective(0, sense=GRB.MINIMIZE)


class TruncatedSetPartition(BasicModel):
    def __init__(self, items, capacity, slope, intercept, machine_patterns,
                 name='', *args, **kwargs):
        super(TruncatedSetPartition, self).__init__(name, *args, **kwargs)

        self.machine_patterns = machine_patterns

        self.items = items
        self.capacity = capacity
        self.slope = slope
        self.intercept = intercept

        # 模型辅助参数
        self.schedule = {}
        self.layouts = {}
        self.pattern_obj_coe = {}
        self.x_index = tuplelist()
        self.M = None
        self.J = None

        # 模型变量
        self.x = None
        self.C_max = None

    def convert_sol(self, *args, **kwargs):
        self.sol = {}
        for m, p in self.x_index:
            if self.x[m, p].x > 0.9:

                if m not in self.sol:
                    self.sol[m] = {}

                self.sol[m][len(self.sol[m])] = self.layouts[m][p]

    def init_params(self, *args, **kwargs):
        for m, patterns in self.machine_patterns.items():
            self.schedule[m] = []
            self.layouts[m] = []
            self.pattern_obj_coe[m] = []
            for ind, items_id in enumerate(patterns):
                self.schedule[m].append(items_id)

                coe = self.intercept + self.slope * len(items_id) + max(
                    self.items[j].p for j in items_id)
                self.pattern_obj_coe[m].append(coe)

                self.layouts[m].append(patterns.get_data(items_id))

                self.x_index.append((m, ind))
        self.M = tuple(self.machine_patterns.keys())
        self.J = tuple(self.items.keys())

    def set_vars(self):
        self.x = self.addVars(self.x_index, vtype=GRB.BINARY, name="x")
        self.C_max = self.addVar(vtype=GRB.CONTINUOUS, name="C_max")

    def set_constrs(self):
        self.addConstrs((quicksum(self.x[m, p] * int(j in self.schedule[m][p])
                                  for m, p in self.x_index) == 1 for j in self.J))

        self.addConstrs((self.C_max >= quicksum(
            self.x[m, p] * self.pattern_obj_coe[m][p] for _, p in self.x_index.select(m, '*')) for m in self.M))

    def set_obj(self):
        self.setObjective(self.C_max, GRB.MINIMIZE)


Item = namedtuple("Item", ["id", "width", "height", "p", "f"])


class IterApproximationSearch:
    def __init__(self, items, capacity, slope, intercept, **kwargs):
        self.items = {i: Item(id=i, width=item[0], height=item[1], p=item[2], f=item[3])
                      for i, item in items.items()}
        self.capacity = capacity
        self.slope = slope
        self.intercept = intercept

        self.lb = self.ub = None
        self.init_patterns = None

        self.sol = None

        # ======================算法运行相关参数======================== #
        self.threads = kwargs.get("threads", 1)
        self.time_limit = kwargs.get("time_limit", 1200)

        # 1. ALNS相关参数
        self.temperature = kwargs.get("T0", 100)
        self.beta = kwargs.get("beta", 0.6)
        self.r = kwargs.get("r", 0.1)
        self.sigma1 = kwargs.get("sigma1", 50)
        self.sigma2 = kwargs.get("sigma2", 10)
        self.sigma3 = kwargs.get("sigma2", 35)
        self.max_time = kwargs.get("max_time", 100)
        self.n_last = kwargs.get("n_last", 20)

        # 2. 模型下界相关参数
        self.lb_time_limit = kwargs.get("lb_time_limit", 100)

        # 3. IASA主循环参数
        self.c_lim = kwargs.get("c_lim", 5)
        self.per_time_limit = kwargs.get("per_time_limit", 100)
        self.max_iter = kwargs.get("max_iter", 20)

        # 4. post-optimize参数
        self.post_model_time_limit = kwargs.get("post_model_time_limit", 10)

        # 算法过程参数
        self.c = 0
        self.iteration = 0
        self.mu = None
        self.machine_patterns = None

        # 需要记录的结果信息
        self.start_time = None
        self.objVal = 0
        self.runtime = 0
        self.ub_rt = None
        self.lb_rt = None
        self.lb_gap = None
        self.diversify_search_num = 0
        self.search_obj = 0
        self.model_runtime = 0
        self.post_runtime = 0
        self.post_gap = 0
        self.post_obj = 0
        self.info = {}

    def init_upper_bound(self):
        """

        :return:
        """
        meta = ALNSPBPMLSIncom2D(self.items, self.capacity, self.intercept, self.slope,
                                 temperature=self.temperature,
                                 beta=self.beta,
                                 r=self.r,
                                 sigma1=self.sigma1,
                                 sigma2=self.sigma2,
                                 sigma3=self.sigma3,
                                 max_time=self.max_time,
                                 n_last=self.n_last,
                                 )

        meta.solve()
        self.machine_patterns = meta.machine_patterns
        self.ub = meta.val  # 智能算法的解作为上界
        self.ub_rt = meta.res.exec_time

        self.sol = {}
        for m, patterns in meta.sol.items():
            self.sol[m] = {}
            for pattern in patterns.values():
                self.sol[m][len(self.sol[m])] = pattern

    def get_remaining_time(self):
        return max(0, self.time_limit - (time.perf_counter() - self.start_time))

    def init_lower_bound(self):
        """

        :return:
        """
        items = {j: (item.width, item.height, item.p, item.f)
                 for j, item in self.items.items()}
        model = Model1DPlus(
            items=items,
            capacity=self.capacity,
            intercept=self.intercept,
            slope=self.slope,
            TimeLimit=min(self.get_remaining_time(), self.lb_time_limit),
            Threads=self.threads,
        )
        model.initialize_model()

        m = len(self.capacity)
        for j, item in self.items.items():
            capable_machines = []
            for k, (w, h) in enumerate(self.capacity, start=1):
                item_w, item_h = item.width, item.height
                if can_accommodate(item_w, item_h, w, h):
                    capable_machines.append(k)

            if len(capable_machines) < m:
                model.model.addConstr(gp.quicksum(model.delta[j, k] for k in capable_machines) >= 1)

        model.model.optimize()
        model.finalize()

        self.lb = model.objVal
        self.lb_rt = model.Runtime
        self.lb_gap = model.Gap

    def init(self):
        """

        :return:
        """
        self.start_time = time.perf_counter()

        self.init_upper_bound()
        self.init_lower_bound()

        self.mu = self.ub

    def is_terminated(self):
        """
        终止条件：
        (1)到达设定时间
        (2)连续c_{lim}次没有优化
        (3)tentative upperbound <= LB
        :return:
        """
        if self.get_remaining_time() <= 0:
            return True

        if self.iteration > self.max_iter:
            return True

        if self.c > self.c_lim:
            return True

        if self.mu - 1 < self.lb:
            return True

        return False

    def integrate_sol(self, search_model):
        sol = {}
        # 遍历调用search模型前的装载方案
        for (m, k), pattern in search_model.traverse_patterns():
            results = pattern.results  # 搜索前该批次的布局

            corners = []  # 保存新批次布局
            regenerate = False  # 标识符，判断是否需要修改该批次
            for corner in results:
                j = corner.id
                if search_model.u[j, m, k].x < 0.1:  # 原批次中的工件j已不再当前批次
                    regenerate = True
                else:
                    corners.append(corner)

            # 存在来自其它批次中的工件
            if not regenerate and search_model.u.sum('*', m, k).getValue() > len(results) + 1e-4:
                regenerate = True
            if regenerate:
                w, h = self.capacity[m]
                pattern = SpaceBased(w, h)  # 初始化空布局

                for j, _, _ in search_model.u_index.select('*', m, k):
                    if search_model.u[j, m, k].x > 0.9:  # 工件j分配到了批次(m, k)
                        if search_model.theta.get((j, m, k), 0) == 0:  # 工件j来自其它批次
                            # 遍历原批次布局内所有free spaces
                            for space in search_model.spaces_in_bin[m, k]:
                                iw, ih = -1, -1
                                ind = (j, *space)
                                if ind in search_model.f_o_index and search_model.f_o[ind].x > 0.9:
                                    iw, ih = self.items[j].width, self.items[j].height
                                elif ind in search_model.f_n_index and search_model.f_n[ind].x > 0.9:
                                    iw, ih = self.items[j].height, self.items[j].width

                                if iw != -1:
                                    xe, ye, we, he = search_model.free_spaces[space]
                                    corners.append(Corner(id=j, x=xe, y=ye, w=iw, h=ih))

                for corner in corners:
                    pattern.renew_spaces(corner, inplace=True, add_item=True)
            if len(pattern.results) == 0:
                continue

            if m not in sol:
                sol[m] = {}
            sol[m][len(sol[m])] = pattern

        return sol

    def search(self):
        """

        :return:
        """
        # 1. solve the search model
        search_model = ParallelMachineLocalSearch(
            self.sol,
            self.mu,
            self.items,
            self.capacity,
            self.slope,
            self.intercept,
            Threads=self.threads,
            TimeLimit=min(self.per_time_limit, self.get_remaining_time())
        )
        search_model.optimize()

        self.model_runtime += search_model.Runtime

        if search_model.model.SolCount == 0:
            self.sol = {m: {k: pattern for k, pattern in patterns.items() if len(pattern.results) > 0}
                        for m, patterns in self.sol.items()}
            return False
        elif search_model.Status in (gp.GRB.TIME_LIMIT, gp.GRB.OPTIMAL):
            self.sol = self.integrate_sol(search_model)
            return True
        else:
            raise ValueError("Unexpected status %d" % search_model.model.Status)

    def add_patterns(self):
        """

        :return:
        """
        for m, patterns in self.sol.items():
            for k, pattern in patterns.items():
                items_id = [corner.id for corner in pattern.results]
                self.machine_patterns[m].add(items_id, item=pattern.results)

    def get_mu_by_sol(self):
        """

        :return:
        """
        makespan = {}
        for m, patterns in self.sol.items():
            for pattern in patterns.values():

                p = max(self.items[cor.id].p for cor in pattern.results) + self.intercept + self.slope * len(
                    pattern.results)
                if m not in makespan:
                    makespan[m] = p
                else:
                    makespan[m] += p
        return max(makespan.values())

    def diversified_search(self):
        """

        :return:
        """
        self.diversify_search_num += 1
        for m, patterns in self.sol.items():
            w, h = self.capacity[m]
            for k, pattern in patterns.items():

                # 先随机每个工件
                if len(pattern.results) > 1:
                    items_id = [corner.id for corner in pattern.results]
                    random.shuffle(items_id)

                    items = {item_id: self.items[item_id] for item_id in items_id}
                    bf = BestFitPackBin(items, w, h)
                    bf.packing(batch_limit=1)

                    if len(bf.results[1]) == len(items):  # 如果重排之后都能放入，则替换解
                        pattern = SpaceBased(w, h)
                        for corner in bf.results[1]:
                            pattern.renew_spaces(corner, inplace=True, add_item=True)
                        self.sol[m][k] = pattern
            # 为每个设备添加一个空批次
            self.sol[m][len(self.sol[m])] = SpaceBased(w, h)

    def post_optimize(self):
        """

        :return:
        """
        model = TruncatedSetPartition(self.items, self.capacity, self.slope, self.intercept,
                                      self.machine_patterns,
                                      TimeLimit=self.post_model_time_limit,
                                      Threads=self.threads)
        model.optimize()

        self.post_runtime = model.Runtime
        self.post_obj = model.objVal
        self.post_gap = model.Gap

        self.sol = model.sol


    def finalize(self):
        self.objVal = self.post_obj
        self.runtime = time.perf_counter() - self.start_time
        print("obj = %d\t runtime = %f" % (self.objVal, self.runtime))

        self.info = {
            'obj': self.objVal,  # 目标值
            'runtime': self.runtime,  # 运行时间
            # 上界的相关信息
            'ub': self.ub,  # 上界目标值
            'alns_runtime': self.ub_rt,  # 运行时间
            # 下界相关信息
            'lb': self.lb,  # 下界
            'lb_runtime': self.lb_rt,  # 下界求解时间
            'lb_gap': self.lb_gap,  # 下界gap
            # IASA主循环
            'init_gap': (self.ub - self.lb) / self.lb,
            'iter': self.iteration,
            'IASA_runtime': self.runtime - self.lb_rt - self.ub_rt,
            'diversify_search_num': self.diversify_search_num,  # 使用多样化搜索策略数目
            'model_runtime': self.model_runtime,  # 模型使用时间
            'search_obj': self.search_obj,  # 主循环之后的求解结果
            # post-optimization
            'patterns_num': sum(len(patterns) for patterns in self.machine_patterns.values()),  # 列数
            'post_runtime': self.post_runtime,  # 求解时间
            'post_gap': self.post_gap,  # 最终gap
            'post_obj': self.post_obj,  # 最终目标值
        }

    def solve(self):
        self.init()  # 初始化
        while not self.is_terminated():  # 当终止条件未达成时
            self.iteration += 1
            print(f"{self.iteration=}")
            self.mu -= 1  # 当前可能的上界

            is_found = self.search()  # 是否找到不超过mu的可行解
            self.add_patterns()  # 将搜索过程中发现的不同pattern添加

            if is_found:  # 如果发现，则设置mu, 并令c=0
                self.mu = self.get_mu_by_sol()
                self.c = 0
            else:  # 否则需要多样化搜索过程
                self.c += 1
                self.mu += 1
                self.diversified_search()

        self.search_obj = self.mu
        self.post_optimize()
        self.finalize()
