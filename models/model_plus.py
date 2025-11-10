from models.model import Model
import gurobipy as gp


class Model1DPlus(Model):
    def __init__(self, items, capacity,
                 slope=0,
                 intercept=0,
                 **kwargs):
        super().__init__(items, capacity,
                         slope=slope,
                         intercept=intercept,
                         **kwargs)
        self.delta = None
        self.c = None

    def initialize_parameters(self):
        super().initialize_parameters()
        self.sizes = {j: self.w[j] * self.h[j] for j in self.J}
        self.c = {k: self.W[k] * self.H[k] for k in self.M}

    def _initialize_model(self):
        u_index = gp.tuplelist(
            (j, i) for f in self.Jf for j in self.Jf[f] for i in self.Jf[f] if
            self.p[i] > self.p[j] or self.p[i] == self.p[j] and i >= j)

        # 初始化模型
        self.model = gp.Model()

        self.u = self.model.addVars(u_index, vtype=gp.GRB.BINARY, name="u")
        self.v = self.model.addVars(self.J, self.M, vtype=gp.GRB.BINARY, name="v")
        self.delta = self.model.addVars(self.J, self.M, name="delta")

        self.C_max = self.model.addVar(name="C_max")

        # 初始化约束
        # 分配约束: 合理的几何分配
        self.model.addConstrs((self.u.sum(j, '*') == 1 for j in self.J))

        self.model.addConstrs((
            self.u[j, b] <= self.u[b, b] for j, b in u_index
        ))

        self.model.addConstrs((
            gp.quicksum(self.sizes[j] * self.u[j, i] for j, _ in u_index.select('*', i))
            <= gp.quicksum(self.c[k] * self.v[i, k] for k in self.M)
            for i in self.J
        ), name="knapsack")

        # 兼容性约束: 通过定义变量下标来完成

        # 加工时间与批次形成表征
        self.model.addConstrs((
            self.u[i, i] == self.v.sum(i, '*') for i in self.J
        ))

        self.model.addConstrs((
            self.v[i, k] <= self.delta[j, k] + (1 - self.u[j, i])
            for k in self.M for j, i in u_index
        ))

        self.model.addConstrs((self.delta.sum(j, '*') == 1 for j in self.J))

        # 目标函数表征
        self.model.addConstrs((
            self.C_max >= gp.quicksum(
                self.p[i] * self.v[i, k] + self.intercept * self.v[i, k] for i in self.J
            ) + self.slope * self.delta.sum('*', k) for k in self.M
        ))

        # 设置目标函数
        self.model.setObjective(self.C_max, gp.GRB.MINIMIZE)


class ModelPlus(Model):
    def __init__(self, items, capacity,
                 slope=0,
                 intercept=0,
                 **kwargs):
        super().__init__(items, capacity,
                         slope=slope,
                         intercept=intercept,
                         **kwargs)

    def _initialize_model(self):
        bi_index = tuple((i, j) for f in self.Jf for i in self.Jf[f] for j in self.Jf[f] if i != j)

        u_index = gp.tuplelist(
            (j, i) for f in self.Jf for j in self.Jf[f] for i in self.Jf[f] if
            self.p[i] > self.p[j] or self.p[i] == self.p[j] and i >= j)

        # 初始化模型
        self.model = gp.Model()

        self.u = self.model.addVars(u_index, vtype=gp.GRB.BINARY, name="u")
        self.v = self.model.addVars(self.J, self.M, vtype=gp.GRB.BINARY, name="v")
        self.delta = self.model.addVars(self.J, self.M, name="delta")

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
            self.u[j, b] <= self.u[b, b] for j, b in u_index
        ))
        self.model.addConstrs((
            self.x[j] + self.w[j] * self.o[j] + self.h[j] * (1 - self.o[j]) <= gp.quicksum(
                self.W[k] * self.delta[j, k] for k in self.M
            ) for j in self.J))

        self.model.addConstrs((
            self.y[j] + self.h[j] * self.o[j] + self.w[j] * (1 - self.o[j]) <= gp.quicksum(
                self.H[k] * self.delta[j, k] for k in self.M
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
            for i, j in bi_index if i < j for b in self.B if (i, b) in u_index and (j, b) in u_index
        ))

        # 兼容性约束: 通过定义变量下标来完成

        # 加工时间与批次形成表征
        self.model.addConstrs((
            self.u[i, i] == self.v.sum(i, '*') for i in self.J
        ))

        self.model.addConstrs((
            self.v[i, k] <= self.delta[j, k] + (1 - self.u[j, i])
            for k in self.M for j, i in u_index
        ))

        self.model.addConstrs((self.delta.sum(j, '*') == 1 for j in self.J))

        # 目标函数表征
        self.model.addConstrs((
            self.C_max >= gp.quicksum(
                self.p[i] * self.v[i, k] + self.intercept * self.v[i, k] for i in self.J
            ) + self.slope * self.delta.sum('*', k) for k in self.M
        ))

        # 设置目标函数
        self.model.setObjective(self.C_max, gp.GRB.MINIMIZE)


class ModelPlus(Model):
    def __init__(self, items, capacity,
                 slope=0,
                 intercept=0,
                 **kwargs):
        super().__init__(items, capacity,
                         slope=slope,
                         intercept=intercept,
                         **kwargs)
        self.delta = None

    def _initialize_model(self):
        bi_index = tuple((i, j) for f in self.Jf for i in self.Jf[f] for j in self.Jf[f] if i != j)

        u_index = gp.tuplelist(
            (j, i) for f in self.Jf for j in self.Jf[f] for i in self.Jf[f] if
            self.p[i] > self.p[j] or self.p[i] == self.p[j] and i >= j)

        # 初始化模型
        self.model = gp.Model()

        self.u = self.model.addVars(u_index, vtype=gp.GRB.BINARY, name="u")
        self.v = self.model.addVars(self.J, self.M, vtype=gp.GRB.BINARY, name="v")
        self.delta = self.model.addVars(self.J, self.M, name="delta")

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
            self.u[j, b] <= self.u[b, b] for j, b in u_index
        ))
        self.model.addConstrs((
            self.x[j] + self.w[j] * self.o[j] + self.h[j] * (1 - self.o[j]) <= gp.quicksum(
                self.W[k] * self.delta[j, k] for k in self.M
            ) for j in self.J))

        self.model.addConstrs((
            self.y[j] + self.h[j] * self.o[j] + self.w[j] * (1 - self.o[j]) <= gp.quicksum(
                self.H[k] * self.delta[j, k] for k in self.M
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
            for i, j in bi_index if i < j for b in self.B if (i, b) in u_index and (j, b) in u_index
        ))

        # 兼容性约束: 通过定义变量下标来完成

        # 加工时间与批次形成表征
        self.model.addConstrs((
            self.u[i, i] == self.v.sum(i, '*') for i in self.J
        ))

        self.model.addConstrs((
            self.v[i, k] <= self.delta[j, k] + (1 - self.u[j, i])
            for k in self.M for j, i in u_index
        ))

        self.model.addConstrs((self.delta.sum(j, '*') == 1 for j in self.J))

        # 目标函数表征
        self.model.addConstrs((
            self.C_max >= gp.quicksum(
                self.p[i] * self.v[i, k] + self.intercept * self.v[i, k] for i in self.J
            ) + self.slope * self.delta.sum('*', k) for k in self.M
        ))

        # 设置目标函数
        self.model.setObjective(self.C_max, gp.GRB.MINIMIZE)
