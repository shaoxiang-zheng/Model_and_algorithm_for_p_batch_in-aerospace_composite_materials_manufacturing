import pathlib
import random


class ProblemData:
    """
    管理算例的类，核心功能包括：
    write: 将该算例数据写入文件
    load_file: 读取特定格式文件加载问ProblemData类
    generate: 基于部分参数随机生成算例
    :param items
    :param capacity
    """

    def __init__(self, items=None, capacity=None):
        self.items = items
        self.capacity = capacity

    def write(self, file_name, overwrite=False):
        """
        文件存在且不覆写时退出，否则写入文件
        :param file_name:
        :param overwrite:
        :return:
        """
        if not overwrite and pathlib.Path(file_name).exists():
            return

        with open(file_name, 'w') as file:
            file.write("n: %d\n" % len(self.items))
            file.write("m: %d\n\n" % len(self.capacity))

            file.write("width\theight\n")
            for w, h in self.capacity:
                file.write("%d\t%d\n" % (w, h))
            file.write("\njob id\twj\thj\tpj\tfj\n")

            for j, (w, h, p, f) in self.items.items():
                file.write("%d\t%d\t%d\t%d\t%d\n" % (j, w, h, p, f))

    def load_file(self, file_name):
        """
        首先校验：仅支持.txt文件
        其次，加载特定格式下的txt文件
        :param file_name:
        :return:
        """
        if not pathlib.Path(file_name).suffix.lower() == '.txt':
            raise ValueError("only '.txt' file is supported!")

        with open(file_name, 'r') as file:
            n = int(file.readline().strip().split()[-1])
            m = int(file.readline().strip().split()[-1])

            file.readline()
            file.readline()

            capacity = []
            for _ in range(m):
                w, h = map(int, file.readline().strip().split())
                capacity.append((w, h))
            self.capacity = capacity

            file.readline()
            file.readline()
            items = {}
            for _ in range(n):
                j, w, h, p, f = map(int, file.readline().strip().split())
                items[j] = (w, h, p, f)
            self.items = items
            return self

    def generate(self, n, m, s, seed=None):
        """
        如果设有随机数种子seed，则添加
        否则，根据输入的参数n m s生成数据
        :param n:
        :param m:
        :param s:
        :param seed:
        :return:
        """
        if seed is not None:
            random.seed(seed)

        # 特定尺寸生成策略下的设备尺寸最大值
        sizes_of_category = {1: 10, 2: 30, 3: 40, 4: 100, 5: 100,
                             6: 300, 7: 100, 8: 100, 9: 100, 10: 100}
        w = h = sizes_of_category[s]
        sizes = [(random.randint(w // 2, w), random.randint(h // 2, h))
                 for _ in range(m)]

        # 特定尺寸生成策略下的工件尺寸最大值
        size_interval = {}
        if s == 1 or s == 2:
            size_interval = {"w_high": 10, "h_high": 10}
        elif s == 3:
            size_interval = {"w_high": 35, "h_high": 35}
        elif s == 4:
            size_interval = {"w_high": 35, "h_high": 35,
                             "w_low": 10, "h_low": 10}
        elif s == 5 or s == 6:
            size_interval = {"w_high": 100, "h_high": 100}

        if 1 <= s <= 6:
            # 本质上每次生成后测试工件是否可以容纳进某个容器
            # 如果不可以，还需要继续生成
            items_list = []
            while n > len(items_list):
                size_interval['n'] = n - len(items_list)  # 待生成的工件数量
                items_list.extend(
                    item for item in self.uniformly_generate(**size_interval)
                    if self.can_least_accommodate(*item, sizes)
                )
        else:
            # 对于s=7-10，则根据论文里生成不同比例的类型
            ps = ((0.7, 0.1, 0.1, 0.1), (0.1, 0.7, 0.1, 0.1),
                  (0.1, 0.1, 0.7, 0.1), (0.1, 0.1, 0.1, 0.7))
            ns = [int(p * n) for p in ps[s - 7]]

            assert sum(ns) == n

            items_list = []
            for type_num, num in enumerate(ns, start=1):
                cur = []
                while num > len(cur):
                    cur.extend(
                        item for item in self.get_2d_items_by_type(w, h, type_num, num - len(cur))
                        if self.can_least_accommodate(*item, sizes)
                    )
                items_list.extend(cur)

        # 生成3个和为n的随机整数，最小为1，最大为n
        n1, n2, n3 = self.random_numbers_with_fix_sum(
            n, 3, 1, n
        )
        assert n1 + n2 + n3 == n and n1 >=1 and n2 >=1 and n3 >=1

        # 生成加工时间
        ps = [random.randint(1, 10) for _ in range(n1)] + \
            [random.randint(10, 20) for _ in range(n2)] + \
            [random.randint(1, 20) for _ in range(n3)]

        # 生成类别
        fs = [1] * n1 + [2] * n2 + [3] * n3
        assert len(items_list) == n

        items = {
            j: (item_w, item_h, p, f) for j, (item_w, item_h), p, f in zip(range(n), items_list, ps, fs)
        }
        self.items = items
        self.capacity = sizes
        return self

    @staticmethod
    def uniformly_generate(w_high, h_high, n, w_low=1, h_low=1):
        """
        生成n个工件尺寸, 每个的w在[w_low, w_high]之间, h在[h_low, h_high]之间
        如果没指定w_low和h_low的值，则默认为1
        :param w_high:
        :param h_high:
        :param n:
        :param w_low:
        :param h_low:
        :return:
        """
        return [
            (random.randint(w_low, w_high), random.randint(h_low, h_high))
            for _ in range(n)
        ]

    @staticmethod
    def can_least_accommodate(item_w, item_h, sizes):
        """
        判断具有特定尺寸的工件(item_w, item_h)是否可以容纳进入至少一个设备中
        :param item_w:
        :param item_h:
        :param sizes:
        :return:
        """
        for w, h in sizes:
            if max(item_w, item_h) <= max(w, h) and min(item_w, item_h) <= min(w, h):
                return True
        return False

    def get_2d_items_by_type(self, w, h, type_num, n):
        """
        生成n个最大宽度为w 最大高度h的类型为type_num的items
        :param w:
        :param h:
        :param type_num:
        :param n:
        :return:
        """
        return [
            self.get_2d_item_by_type(w, h, type_num) for _ in range(n)
        ]

    @staticmethod
    def get_2d_item_by_type(w, h, type_num):
        """
        根据最大宽度w 最大高度h以及类型生成单个item
        :param w:
        :param h:
        :param type_num:
        :return:
        """
        assert type_num in (1, 2, 3, 4)
        match type_num:
            case 1:
                return random.randint(int(2 * w / 3), w), random.randint(1, int(h / 2))
            case 2:
                return random.randint(1, int(w / 2)), random.randint(int(2 * h / 3), h)
            case 3:
                return random.randint(int(w / 2), w), random.randint(int(h / 2), h)
            case 4:
                return random.randint(1, int(w / 2)), random.randint(1, int(h / 2))

    @staticmethod
    def random_numbers_with_fix_sum(total, n, min_num, max_num):
        """
        生成n个和为total的随机证书，每个随机数的最小值和最大值分别为min_num和max_num
        :param total:
        :param n:
        :param min_num:
        :param max_num:
        :return:
        """
        assert n * min_num <= total <= n * max_num
        numbers = []
        for i in range(n):
            if i < n - 1:
                num = random.randint(min_num, min(max_num, total - min_num * (n - i - 1)))
            else:
                num = total
            numbers.append(num)
            total -= num
        return numbers