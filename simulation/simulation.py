"""
《航空复材热压成型制造并行机调度模型与算法》仿真代码
"""
import pathlib
from functools import partial

from problem_data import ProblemData
from models import optimize_model
from algorithms import solve
import pandas as pd
import time


def print_cur_time(prefix="", suffix=""):
    print("{}{}{}".format(prefix, time.strftime("%Y-%m-%d %H:%M:%S"), suffix))


class Simulation:
    def __init__(self):
        # 工件规模
        self.job_scales = (20, 40, 60, 80, 100)
        # 机器规模
        self.machine_scales = (2, 3, 5)
        # 尺寸生成规模,对应于文章的Table 3
        self.size_categories = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

        # 重复次数：即每种参数组合下的算例数量
        self.repeat_times = 10

        # 准备时间的斜率和截距
        self.slope, self.intercept = 1, 1

        # 创建存储算例 结果以及图表的文件夹
        self.instances_dir = r'instances'
        self.results_dir = r'results'
        self.diagrams_dir = r'diagrams'
        # 创建上述文件夹
        pathlib.Path(self.instances_dir).mkdir(parents=True, exist_ok=True)
        pathlib.Path(self.results_dir).mkdir(parents=True, exist_ok=True)
        pathlib.Path(self.diagrams_dir).mkdir(parents=True, exist_ok=True)

    def write_instances(self, overwrite=False):
        """
        对每种参数组合（包括重复次数t）：
        (1) 生成文件名
        (2) 如果文件存在且不覆写，则跳过该参数组合
        (3) 如果文件不存在，生成对应组合下算例并写入相应文件
        :param overwrite:
        :return:
        """
        for n, m, s, t in self.traverse():
            file_path = pathlib.Path(self.instances_dir) / f"{n}-{m}-{s}-{t}.txt"

            # 如果文件存在且不覆写，则跳过该组合
            if pathlib.Path(file_path).exists() and not overwrite:
                continue

            instance = ProblemData().generate(n=n, m=m, s=s)
            instance.write(file_path, overwrite=overwrite)
            exit()

    def run(self):
        """
        分别运行模型和本文提出的算法IASA
        :return:
        """
        # self.run_model()

        self.run_method()

    def simulate(self):
        pass

    def traverse(self, **kwargs):
        """
        返回所有可能的参数组合
        :return:
        """
        n_ranges = kwargs.get("n_ranges", self.job_scales)
        for n in n_ranges:
            for m in self.machine_scales:
                for s in self.size_categories:
                    for t in range(1, self.repeat_times + 1):
                        yield n, m, s, t

    def run_model(self):
        """
        对于优化前后的两个模型：
        (1) 比较松弛模型的结果并记录
        (2) 比较小规模(n=20)的结果并记录
        :return:
        """

        # 定义获取模型结果的函数
        def get_model_ans(model_):
            return model_.objVal, model_.Runtime, model_.Status, model_.Gap

        # 定义获取松弛模型结果的函数
        def get_relaxed_model_ans(model_):
            return model_.objVal, model_.Runtime, model_.Status

        # 定义基于特定实例和模型类型生成结果的方法
        def get_model_sol(ins, model_type, get_ans_method):
            model_ = optimize_model(
                model_type,
                ins,
                self.slope,
                self.intercept,
                **params
            )
            return get_ans_method(model_)

        # 设置模型求解参数：单线程，时间限制3600s
        params = {"Threads": 1, "TimeLimit": 3600, "relaxed": True}

        # 设置指标
        mip_columns = ('obj', 'RT', 'Status', 'Gap')
        relaxed_columns = ('obj', 'RT', 'Status')

        # 定义根据模型类型 和 模型松弛状态写入csv文件的方法
        def run_model(model_type, get_ans_method, columns, csv_file_name, **kwargs):
            write_model_sol = partial(
                get_model_sol,
                model_type=model_type,
                get_ans_method=get_ans_method
            )
            self.simulate_framework(columns, csv_file_name, method=write_model_sol, **kwargs)

        # 1. 比较松弛模型结果
        run_model(
            model_type="ModelPlus",
            get_ans_method=get_relaxed_model_ans,
            columns=relaxed_columns,
            csv_file_name="Model_relaxed.csv"
        )
        run_model(
            model_type="Model",
            get_ans_method=get_relaxed_model_ans,
            columns=relaxed_columns,
            csv_file_name="Model_compared_relaxed.csv"
        )

        # 2. 比较小规模模型结果
        params["relaxed"] = False
        run_model(
            model_type="Model",
            get_ans_method=get_model_ans,
            columns=mip_columns,
            csv_file_name="Model_compared.csv",
            n_ranges=(20,)
        )
        run_model(
            model_type="ModelPlus",
            get_ans_method=get_model_ans,
            columns=mip_columns,
            csv_file_name="Model.csv",
        )

    def run_method(self):
        """

        :return:
        """
        params = {
            "threads": 1,
            "time_limit": 1200,
            # 智能算法参数
            "T0": 100,
            "beta": 0.6,
            "r": 0.1,
            "sigma1": 50,
            "sigma2": 50,
            "sigma3": 50,
            "max_time": 100,
            "n_last": 20,
            # 模型求解下界的参数
            "lb_time_limit": 100,
            # IASA主循环参数
            "c_lim": 5,
            "per_time_limit": 100,
            "max_iter": 20,
            "post_model_time_limit": 10
        }

        def get_algorithm_sol(ins):
            ans = solve("IASA", ins, self.slope, self.intercept, **params)
            return list(ans.info.values())

        columns = (
            'obj',
            'runtime',
            'ub',
            'alns_runtime',
            'lb',
            'lb_runtime',
            'lb_gap',
            'init_gap',
            'iter',
            'IASA_runtime',
            'diversify_search_num',
            'model_runtime',
            'search_obj',
            'patterns_num',
            'post_runtime',
            'post_gap',
            'post_obj'
        )
        self.simulate_framework(columns, csv_file_name='IASA.csv', method=get_algorithm_sol)

    def simulate_framework(self, columns, csv_file_name, method, **kwargs):
        """
        对每个算例:
          (1) 加载算例得到ProblemData
          (2) 判断当前算例是否被其它进程计算，如果是则退出
          (3) 没有的话先占用算例t, 而后计算, 得到的结果再返回文件
        :param columns:
        :param csv_file_name:
        :param method:
        :param kwargs:
        :return:
        """
        for n, m, s, t in self.traverse(**kwargs):
            # 加载算例
            instance = ProblemData().load_file(
                pathlib.Path(self.instances_dir) / f"{n}-{m}-{s}-{t}.txt"
            )

            # 创建存储结果的文件夹 和 对应的csv文件
            ins_dir = pathlib.Path(self.results_dir) / f"n={n},m={m},s={s}"
            file_name = ins_dir / csv_file_name
            pathlib.Path(ins_dir).mkdir(parents=True, exist_ok=True)

            # 判断是否存在线程运算实例t,存在则返回的df为None
            df = self.read_df(file_name, columns, t)
            if df is None:
                continue

            print_cur_time("\n", "n=%d m=%d s=%d t=%d %s" % (n, m, s, t, csv_file_name))

            # 获取求解结果
            ans = method(instance)

            # 从文件读取df, 然后将结果添加进去, 最后存回文件
            df = pd.read_csv(file_name, index_col=0)
            df.loc[t, :] = {col: v for col, v in zip(columns, ans)}
            df.to_csv(file_name)

    @staticmethod
    def read_df(file_name, columns, t):
        """
        本质上：对于该文件中的实例t:
          如果存在t, 即t被占用, 不做任何操作，返回
          如果不存在t, 则当前进程占用t行, 并存入csv文件
        :param file_name:
        :param columns:
        :param t:
        :return:
        """
        new_df = pd.DataFrame(columns=columns, index=(t,))
        if pathlib.Path(file_name).exists():
            df = pd.read_csv(file_name, index_col=0)
            if t in df.index:
                return None
            df = pd.concat([df, new_df])
        else:
            df = new_df
        df.to_csv(file_name)
        return df


if __name__ == '__main__':
    si = Simulation()  # 实例化仿真类

    # 将数据随机生成并写入(overwrite表示是否覆盖，默认为否)
    si.write_instances(overwrite=False)

    # 运行所有的结果
    si.run()

    # 整理数据并形成图表
    si.simulate()
