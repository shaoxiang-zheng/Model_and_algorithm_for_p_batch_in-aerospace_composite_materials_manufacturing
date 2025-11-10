import gurobipy as gp
import os
import time


class Model:
    def __init__(self, items, capacity,
                 slope=0,
                 intercept=0,
                 **kwargs):
        # 实例相关参数
        self.items = items
        self.capacity = capacity
        self.slope = slope
        self.intercept = intercept
        self.p = self.f = None  # 加工时间和类别

        # 集合
        self.J = self.B = self.M = None
        self.f = None
        self.Jf = None
        self.sizes = None
        self.w = self.h = None
        self.W = self.H = None

        # 模型相关参数
        self.model = None
        self.u = self.v = None
        self.x, self.y = None, None
        self.l, self.b = None, None
        self.o = None
        self.q = None
        self.C_max = None
        self.relaxed = kwargs.get('relaxed', False)  # 默认不是松弛模型

        # 模型求解相关参数
        self.OutputFlag = kwargs.get("OutputFlag", False)
        self.TimeLimit = kwargs.get("TimeLimit", float("inf"))
        self.Threads = kwargs.get("Threads", os.cpu_count())

        # 模型求解结果
        self.Runtime = 0
        self.objVal = None
        self.Status = None
        self.Gap = None
        self.sol = None  # 求解得到的当前最优解

        # 其他参数
        self.OutputSolFlag = kwargs.get("OutputSolFlag", False)
        self.verbose = kwargs.get("verbose", False)
        self.start_time = time.perf_counter()

    def optimize(self):

        self.initialize_model()

        self._optimize()

        self.finalize()

    def initialize_parameters(self):
        self.J = tuple(j for j in self.items.keys())  # FIXME
        n = len(self.J)
        self.M = tuple(range(1, len(self.capacity) + 1))
        self.B = tuple(b for k in self.M for b in range(n * (k - 1) + 1, n * k + 1))
        self.W = {k: self.capacity[k - 1][0] for k in self.M}
        self.H = {k: self.capacity[k - 1][1] for k in self.M}
        self.w = {j: self.items[j][0] for j in self.J}
        self.h = {j: self.items[j][1] for j in self.J}
        self.p = {j: self.items[j][2] for j in self.J}
        self.f = {j: self.items[j][3] for j in self.J}
        self.sizes = {j: (self.w[j], self.h[j]) for j in self.J}
        self.Jf = {}
        for j, f in self.f.items():
            self.Jf.setdefault(f, []).append(j)

    def _initialize_model(self):
        bi_index = tuple((i, j) for i in self.J for j in self.J if i != j)

        # 初始化模型
        self.model = gp.Model()

        # 初始化变量
        self.u = self.model.addVars(self.J, self.B, vtype=gp.GRB.BINARY, name="u")
        self.v = self.model.addVars(self.B, vtype=gp.GRB.BINARY, name="v")
        self.q = self.model.addVars(self.B, name="q")
        self.x = self.model.addVars(self.J, name="x")
        self.y = self.model.addVars(self.J, name="y")
        self.o = self.model.addVars(self.J, vtype=gp.GRB.BINARY, name="o")
        self.l = self.model.addVars(bi_index, vtype=gp.GRB.BINARY, name="l")
        self.b = self.model.addVars(bi_index, vtype=gp.GRB.BINARY, name="b")

        self.C_max = self.model.addVar(name="C_max")

        # 初始化约束
        n = len(self.J)
        # 分配约束: 合理的几何分配
        self.model.addConstrs((self.u.sum(j, '*') == 1 for j in self.J))

        self.model.addConstrs((
            self.x[j] + self.w[j] * self.o[j] + self.h[j] * (1 - self.o[j]) <= gp.quicksum(
                self.u[j, b] * self.W[(b - 1) // n + 1] for b in self.B
            ) for j in self.J))

        self.model.addConstrs((
            self.y[j] + self.h[j] * self.o[j] + self.w[j] * (1 - self.o[j]) <= gp.quicksum(
                self.u[j, b] * self.H[(b - 1) // n + 1] for b in self.B
            ) for j in self.J))

        w_max = max(self.W.values())
        h_max = max(self.H.values())
        self.model.addConstrs((
            self.x[i] + self.w[i] * self.o[i] + self.h[i] * (1 - self.o[i]) <= self.x[j] + w_max * (1 - self.l[i, j])
            for i, j in bi_index))

        self.model.addConstrs((
            self.y[i] + self.h[i] * self.o[i] + self.w[i] * (1 - self.o[i]) <= self.y[j] + h_max * (1 - self.b[i, j])
            for i, j in bi_index))

        self.model.addConstrs((
            self.u[i, b] + self.u[j, b] - 1 <= self.l[i, j] + self.l[j, i] + self.b[i, j] + self.b[j, i]
            for i, j in bi_index if i < j for b in self.B
        ))

        # 兼容性约束
        self.model.addConstrs((
            self.u[i, b] + self.u[j, b] <= 1 for b in self.B
            for f in self.Jf for f1 in self.Jf if f != f1 for i in self.Jf[f] for j in self.Jf[f1]
        ))

        # 加工时间与批次形成表征
        self.model.addConstrs((self.v[b] >= self.u[j, b] for j in self.J for b in self.B))
        self.model.addConstrs((self.q[b] >= self.u[j, b] * self.p[j] for j in self.J for b in self.B))

        # 目标函数表征
        self.model.addConstrs((self.C_max >= gp.quicksum(
            self.q[b] + self.intercept * self.v[b] + self.slope * self.u.sum('*', b)
            for b in range(n * (k - 1) + 1, n * k + 1)) for k in self.M))

        # 设置目标函数
        self.model.setObjective(self.C_max, gp.GRB.MINIMIZE)

    def initialize_model(self):
        # 初始化 参数
        self.initialize_parameters()

        self._initialize_model()

        if self.relaxed:  # 松弛模型
            self.model.update()
            for v in self.model.getVars():
                v.vtype = gp.GRB.CONTINUOUS

        # 初始化模型求解参数
        self.model.setParam("Threads", self.Threads)
        self.model.Params.OutputFlag = self.OutputFlag
        self.model.Params.TimeLimit = self.TimeLimit

    def _optimize(self):
        self.model.optimize()

    def finalize(self):
        self.Runtime = time.perf_counter() - self.start_time
        if self.model.solCount > 0:
            self.objVal = self.model.ObjVal

        self.Status = self.model.Status

        if hasattr(self.model, "MIPGap"):
            self.Gap = self.model.MIPGap

        if self.OutputSolFlag:
            if self.verbose:
                print(f"Solving model {self.__class__.__name__} "
                      f"in {self.Runtime} seconds, while obj={self.objVal} "
                      f"and status={self.Status}")
