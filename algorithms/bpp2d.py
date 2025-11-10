#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @Time: 2021/10/8 15:17
# Author: Zheng Shaoxiang
# @Email: zhengsx95@163.com
# Description:
from algorithms.pack_item import Corner
import numpy as np
import time
import copy

from typing import List, Dict, Tuple
from collections import defaultdict

INF = float('inf')



class Deque:
    def __init__(self):
        self.head, self.tail = LinkedNode(), LinkedNode()  # head and tail
        self.head.next = self.tail
        self.tail.prior = self.head
        self.size = 0

    def __repr__(self):
        s = "["
        p = self.head
        while p.next.next is not None:
            p = p.next
            s += f"{p.key},"
        s += "]"
        return s

    def empty(self):
        return self.size == 0

    def append(self, key):
        self.size += 1
        node = LinkedNode(key=key)
        node.next = self.tail
        node.prior = self.tail.prior
        self.tail.prior.next = node
        self.tail.prior = node

    def appendleft(self, key):
        self.size += 1
        node = LinkedNode(key=key)
        node.prior = self.head
        node.next = self.head.next
        self.head.next.prior = node
        self.head.next = node

    def pop(self):
        assert not self.empty()
        self.size -= 1
        node = self.tail.prior
        self.tail.prior = self.tail.prior.prior
        self.tail.prior.next = self.tail
        return node.key

    def popleft(self):
        assert not self.empty()
        self.size -= 1
        node = self.head.next
        self.head.next = self.head.next.next
        self.head.next.prior = self.head
        return node.key

    def get_head(self):
        assert not self.empty()
        return self.head.next.key

    def get_tail(self):
        assert not self.empty()
        return self.tail.prior.key


class DoubleLinkList(Deque):
    def __init__(self):
        super().__init__()

    def copy(self):
        dll = DoubleLinkList()
        for node in self:
            dll.append(node.copy())

    def __str__(self):
        return str(self.__repr__())

    def __iter__(self):
        _p = self.head
        while _p.next.next is not None:  # 当p的下一个节点不为尾结点
            yield _p.next
            _p = _p.next

    @staticmethod
    def replace(node, new_node):
        new_node.next = node.next
        new_node.prior = node.prior
        node.prior.next = new_node
        node.next.prior = new_node

    def insert(self, index, node):
        """
        将node添加到双向链表中的第index个位置，index从0开始，且头结点和尾结点不作为计数
        :param index: int size >= index >= 0
        :param node: Node()
        :return:
        """
        assert 0 <= index <= self.size
        p = self.head
        for _ in range(index):
            p = p.next

        node.prior = p
        node.next = p.next

        p.next.prior = node
        p.next = node
        self.size += 1

    def insert_before(self, node, new_node):
        self.insert_after(node.prior, new_node)

    def insert_after(self, node, new_node):
        new_node.next = node.next
        node.next.prior = new_node
        node.next = new_node
        new_node.prior = node
        self.size += 1

    def pop_node(self, node):
        node.prior.next = node.next
        node.next.prior = node.prior
        self.size -= 1

class Segment:
    __slots__ = ['x', 'y', 'w']

    def __init__(self, x, y, w):
        self.x, self.y = x, y
        self.w = w

    def __repr__(self):
        return f"(x={self.x},y={self.y},width={self.w})"

    def __hash__(self):
        return hash((self.x, self.y, self.w))

    def __eq__(self, other):
        return self.y == other.y

    def __le__(self, other):
        return self.y <= other.y

    def __gt__(self, other):
        return not self.__le__(other)

    def __ge__(self, other):
        return self.y >= other.y

    def __lt__(self, other):
        return not self.__ge__(other)


class LinkedNode:
    """
    Node in Linked list
    """

    def __init__(self, key=None):
        self.key = key
        self.prior, self.next = None, None

    def copy(self, only_key=True):
        if only_key:
            return LinkedNode(copy.deepcopy(self.key))

    def __eq__(self, other):
        return self.key == other.key

    def __le__(self, other):
        return self.key <= other.key

    def __gt__(self, other):
        return not self.__le__(other)

    def __ge__(self, other):
        return self.key >= other.key

    def __lt__(self, other):
        return not self.__ge__(other)

    def __str__(self):
        return str(self.key)

    def __repr__(self):
        return str(self.key)


class TreeNode:
    __slots__ = ['key', 'value', 'left', 'right', 'height']

    def __init__(self, key, value=None):
        self.key = key
        self.value = value
        self.left, self.right = None, None
        self.height = 0



class MinHeap:
    def __init__(self, data=None):
        if data is not None:
            assert isinstance(data, list), "inputs should be list"
        self.info = {}  # (x, y, w)->index
        self.size = 0
        if data is None:
            self.data = []
        else:
            self.data = data
            # raise NotImplementedError()

    def copy(self):

        heap = MinHeap(copy.deepcopy(self.data))
        heap.size = self.size
        heap.info = self.info.copy()
        return heap

    def __repr__(self):
        return str(self.data)

    def __getitem__(self, item):
        return self.data[item]

    def __setitem__(self, key, value):
        self.data[key] = value

    def __len__(self):
        return len(self.data)

    def empty(self):
        return self.size == 0

    def top(self):
        return self.data[0]

    def push(self, item):
        self.data.append(item)
        self.size += 1
        self.info[item.key] = self.size - 1
        self._siftdown(0, self.size - 1)

    def pop(self):
        last_item = self.data.pop()
        self.info.pop(last_item.key)
        self.size -= 1
        if self.data:
            return_item = self.data[0]
            self.data[0] = last_item
            self.info.pop(return_item.key)

            self._siftup(0)
            return return_item
        return last_item

    def delete(self, item):
        pos = self.info[item.key]  # 获取该元素位置
        last_item = self.data.pop()
        self.info.pop(last_item.key)
        self.size -= 1
        if pos == self.size:
            return

        if self.data:
            self.info.pop(item.key)
            self.data[pos] = last_item
            self._siftup(pos)
            self._siftdown(0, pos)  # 如果被删除元素在最下一层需要考虑向上

    def replace(self, item, new_item):
        pos = self.info[item.key]
        self.info.pop(item.key)
        self.info[new_item.key] = pos
        end_pos = self.size
        if pos == 0:
            self.data[0] = new_item
            self._siftup(0)
            return

        parent_pos = (pos - 1) >> 1

        if new_item == self.data[parent_pos]:
            self.data[pos] = new_item
        elif new_item < self.data[parent_pos]:
            self._siftdown(0, pos)
        else:
            child_pos = 2 * pos + 1
            if child_pos >= end_pos:
                self.data[pos] = new_item
                return
            right_pos = child_pos + 1
            if right_pos < end_pos and self.data[child_pos] >= self.data[right_pos]:
                child_pos = right_pos
            if new_item > self.data[child_pos]:
                self._siftup(pos)
            else:
                self.data[pos] = new_item

    def _siftup(self, pos):
        end_pos = len(self.data)
        start_pos = pos
        new_item = self.data[pos]
        child_pos = 2 * pos + 1
        while child_pos < end_pos:
            right_pos = child_pos + 1
            if right_pos < end_pos:
                if not self.data[child_pos] < self.data[right_pos]:
                    child_pos = right_pos

            self.data[pos] = self.data[child_pos]
            self.info[self.data[child_pos].key] = pos
            pos = child_pos
            child_pos = 2 * pos + 1
        self.data[pos] = new_item
        self.info[new_item.key] = pos
        self._siftdown(start_pos, pos)

    def _siftdown(self, start_pos, pos):
        new_item = self.data[pos]
        while pos > start_pos:
            parent_pos = (pos - 1) >> 1
            parent = self.data[parent_pos]
            if new_item < parent:
                self.data[pos] = parent

                self.info[parent.key] = pos
                pos = parent_pos
                continue
            break
        self.data[pos] = new_item
        self.info[new_item.key] = pos



class Results(list):
    def __init__(self):
        super().__init__()


class BalancedBinaryTree:
    """
    (1) for a node, all values in left-child tree are less than the value of the node;
    and all values in right-child tree are greater than the value of the node
    (2) for a node, the difference between its left-child tree and right-child tree is
    not greater than 1

    Example:
    bbt = BalanceBinaryTree()

    bbt.insert(key, value)  # insert a node
    bbt.delete(key)  # delete a node

    m = bbt.find_min() # find the node with minimal value
    M = bbt.find_max() # find the node with maximal value

    """

    def __init__(self):
        self.root = None

    @property
    def is_valid(self):
        def _valid(root, _min, _max):
            if root is None:
                return True
            if _min is not None and root.key <= _min.key:
                return False
            if _max is not None and root.key >= _max.key:
                return False
            return _valid(root.left, _min, root) and _valid(root.right, root, _max)

        def height(root):
            if root is None:
                return 0
            return max(height(root.left), height(root.right)) + 1

        def is_balanced(root):
            if root is None:
                return True
            return abs(height(root.left) - height(root.right)) <= 1 and is_balanced(
                root.left) and is_balanced(root.right)

        return _valid(self.root, None, None) and is_balanced(self.root)

    def breadth_first(self):
        queue = [self.root]
        while queue:
            node = queue.pop(0)
            if node is None:
                break
            assert node.key[-1] == node.value.id
            if node.left is not None:
                queue.append(node.left)

            if node.right is not None:
                queue.append(node.right)

    def preorder(self):
        """
        前序遍历
        :return:
        """

        def preorder(node):
            if node is None:
                return
            if node.left is not None:
                preorder(node.left)

            if node.right is not None:
                preorder(node.right)

        preorder(self.root)

    def inorder(self):
        """
        中序遍历
        :return:
        """

        def inorder(node):
            if node is None:
                return
            if node.left is not None:
                inorder(node.left)

            if node.right is not None:
                inorder(node.right)

        inorder(self.root)

    def find_min(self):
        if self.root is None:
            return None
        return self._find_min(self.root)

    def find_max(self):
        if self.root is None:
            return None
        return self._find_max(self.root)

    def _find_min(self, node):
        if node.left:
            return self._find_min(node.left)
        else:
            return node

    def _find_max(self, node):
        if node.right:
            return self._find_max(node.right)
        else:
            return node

    @staticmethod
    def height(node):
        if node is None:
            return -1
        return node.height

    def single_left_rotate(self, node):
        k = node.left
        node.left = k.right
        k.right = node
        node.height = max(self.height(node.right), self.height(node.left)) + 1
        k.height = max(self.height(k.left), node.height) + 1
        return k

    def single_right_rotate(self, node):
        k = node.right
        node.right = k.left
        k.left = node
        node.height = max(self.height(node.right), self.height(node.left)) + 1
        k.height = max(self.height(k.right), node.height) + 1
        return k

    def double_left_rotate(self, node):
        node.left = self.single_right_rotate(node.left)
        return self.single_left_rotate(node)

    def double_right_rotate(self, node):
        node.right = self.single_left_rotate(node.right)
        return self.single_right_rotate(node)

    def insert(self, key, value):
        if self.root is None:  # 空树直接插入
            self.root = TreeNode(key, value)
        else:
            self.root = self._insert(key, value, self.root)

    def _insert(self, key, value, node):
        if node is None:
            node = TreeNode(key, value)
        elif key < node.key:
            node.left = self._insert(key, value, node.left)
            if self.height(node.left) - self.height(node.right) == 2:
                if key < node.left.key:
                    node = self.single_left_rotate(node)
                elif key > node.left.key:
                    node = self.double_left_rotate(node)
                else:
                    raise ValueError("Can't insert a same node into the Tree")
        elif key > node.key:
            node.right = self._insert(key, value, node.right)
            if self.height(node.right) - self.height(node.left) == 2:
                if key > node.right.key:
                    node = self.single_right_rotate(node)
                elif key < node.right.key:
                    node = self.double_right_rotate(node)
                else:
                    raise ValueError("Can't insert a same node into the Tree")
        node.height = max(self.height(node.right), self.height(node.left)) + 1
        return node

    def delete(self, key):
        if self.root is None:
            pass
        else:
            self.root = self._delete(key, self.root)

    def _delete(self, key, node):
        if node is None:
            raise KeyError("Cannot delete a node from an empty tree")
        elif key < node.key:
            node.left = self._delete(key, node.left)
            if self.height(node.right) - self.height(node.left) == 2:
                if self.height(node.right.right) >= self.height(node.right.left):
                    node = self.single_right_rotate(node)
                else:
                    node = self.double_right_rotate(node)
            node.height = max(self.height(node.left), self.height(node.right)) + 1
        elif key > node.key:
            node.right = self._delete(key, node.right)
            if self.height(node.left) - self.height(node.right) == 2:
                if self.height(node.left.left) >= self.height(node.left.right):
                    node = self.single_left_rotate(node)
                else:
                    node = self.double_left_rotate(node)
            node.height = max(self.height(node.left), self.height(node.right)) + 1
        elif node.left and node.right:
            if node.left.height <= node.right.height:
                min_node = self._find_min(node.right)
                node.key = min_node.key
                node.value = min_node.value
                node.right = self._delete(node.key, node.right)
            else:
                max_node = self._find_max(node.left)
                node.key = max_node.key
                node.value = max_node.value
                node.left = self._delete(node.key, node.left)
            node.height = max(self.height(node.left), self.height(node.right)) + 1
        else:
            if node.right:
                node = node.right
            else:
                node = node.left
        return node


class IntervalTreeNode(TreeNode):
    def __init__(self, a, b, key=None, value=None):
        super().__init__(key, value)
        self.a, self.b = a, b
        self.parent = None


class IntervalTree:
    """
    Given a sequence with n numbers, to inquire the minimal value in interval [c, d]

    Example:
    sequence = [2, 1, 5, 6, 4, 2, 8]
    it = IntervalTree(sequence)

    it.find_min(1, 5)
    Output: 1

    it.delete(1)
    # sequence = [2, inf, 5, 6, 4, 2, 8]

    it.find_min(1, 5)
    Output: 2
    """

    def __init__(self, sequence):
        self.sequence = sequence
        self.root = IntervalTreeNode(0, len(sequence) - 1)
        self.hash = {(0, len(sequence) - 1): self.root}  # {(a, b): TreeNode()}
        self._construction_tree()

    def _construction_tree(self):
        def recur(node):
            start, end = node.a, node.b
            if start == end:
                node.value = self.sequence[start]
                return node.value

            mid = int((start + end) / 2)
            left_node = IntervalTreeNode(start, mid)
            right_node = IntervalTreeNode(mid + 1, end)
            node.left = left_node
            node.right = right_node
            left_node.parent, right_node.parent = node, node
            self.hash[start, mid] = left_node
            self.hash[mid + 1, end] = right_node
            node.value = min(recur(node.left), recur(node.right))
            return node.value

        recur(self.root)

    def delete(self, pos):
        """
        删除位置pos上的元素
        :param pos:
        :return:
        """
        self.sequence[pos] = INF

        # method 1: 从叶子节点开始更新，直到子代节点不影响父节点为止
        node = self.hash[pos, pos]
        node.value = INF
        while node.parent is not None:
            node = node.parent
            val = node.value
            node.value = min(node.left.value, node.right.value)
            if val == node.value:
                break

        # method 2: 递归更新，从根节点开始，类似数的构建
        # def recur(node):
        #     if node.a == node.b:
        #         if node.a == pos:
        #             node.value = INF
        #         return node.value
        #
        #     if node.left.a <= pos <= node.left.b:
        #         node.value = min(recur(node.left), node.right.value)
        #     elif node.right.a <= pos <= node.right.b:
        #         node.value = min(node.left.value, recur(node.right))
        #     return node.value
        #
        # recur(self.root)

    def find_min(self, c, d):
        """
        查找在索引位置[c, d]之间的最小值
        :param c:
        :param d:
        :return:
        """
        if not self.root.a <= c <= d <= self.root.b:
            return INF

        def recur(node, sp, ep):
            # 如果起止节点相同(叶子节点)或区间与当前节点重复，直接返回
            if sp == ep:
                return self.sequence[sp]
            if (node.a, node.b) == (sp, ep):  # 查询区间与当前节点区间重复
                return node.value

            if node.left.a <= sp <= ep <= node.left.b:
                return recur(node.left, sp, ep)
            if node.right.a <= sp <= ep <= node.right.b:
                return recur(node.right, sp, ep)
            # 递归更新其左右节点
            lm, rm = INF, INF
            if sp <= node.left.b:
                lm = recur(node.left, sp, node.left.b)
            if ep >= node.right.a:
                rm = recur(node.right, node.right.a, ep)
            return min(lm, rm)

        m = recur(self.root, c, d)
        return m


class BottomLeftStrip:
    """
    idea：for each item, start from right-up corner, move the item downward and leftward in turn until
    the item cannot move (touch other items or the boundary of the bin)

    inputs:
    items = {item_id: Item(id width height)} -> dict
    width -> int (float)
    height -> int (float)

    outputs: :return:
          self.results = [Corner(id= x= y= width= height=),...] list[<class Corner>]

    调用:
    from utility.items import get_2d_item
    Item = get_2d_item()
    # items = {item_id: Item(id=item_id, width=width, height=height)}
    items = {1: Item(id=1, width=1, height=3), 2: Item(id=2, width=2, height=3)}
    width = 10
    bl = BottomLeftStrip(items, width)
    bl.packing()

    """

    def __init__(self, items, width, height=INF, *args, **kwargs):
        self.items = items
        self.width, self.height = width, height
        self.results = []  # for final layouts

    def packing(self):
        raise NotImplementedError("This method has not been implemented!")


class BestFitStrip(BottomLeftStrip):
    """
    idea: first rotate all items such that width >= width, then sort items by their width in a non-increasing order,
    breaking the tie by sorting items in a non-increasing order of height

    each time, for the lowest gap, choose the 'best fit' item to pack

    inputs:
    items = {item_id: Item(id width height)} -> dict
    width -> int (float)
    height -> int (float)

    outputs: :return:
          self.results = [Corner(id= x= y= width= height=),...] list[<class Corner>]

    # items = {item_id: Item(id=item_id, width=width, height=height)}
    items = {1: Item(id=1, width=1, height=3), 2: Item(id=2, width=2, height=3)}
    width = 10
    bl = BestFitStrip(items, width)
    bl.packing()

    """

    def __init__(self, items, width, height=INF, *args, **kwargs):
        super().__init__(items, width, height, *args, **kwargs)
        self._init()
        self.is_further_optimize = kwargs.get("is_further_optimize", False)
        self.items_by_policy = None

    def _init(self):
        self.skyline = np.zeros(self.width, dtype=int)
        self.gap = (0, 0, self.width)

    def preprocessing_for_items(self) -> List:
        # sort all items
        items = []
        for item in self.items.values():
            if item.width < item.height:
                item = item._replace(width=item.height, height=item.width)
            items.append(item)
        # 按照宽度降序和高度降序的规则排序
        items.sort(key=lambda x: (x.width, x.height), reverse=True)
        return items

    @property
    def is_terminate(self, *args, **kwargs):
        if not self.items_by_policy:
            return True
        if self.gap is None:
            return True
        return False

    def find_best_fit_item(self, *args, **kwargs):
        """
        在当前gap和items下选择最好的item
        items: [Item(id width height)]  按照宽度和高度降序
        """
        items = kwargs.get("items")
        best_item = None
        index = -1
        gap_x, gap_y, gap_w = self.gap
        for index, item in enumerate(items):
            if item.width <= gap_w and gap_y + item.height <= self.height:
                # In this condition, three scenarios may occur:
                # (1.1) this is the first item can fit, so it is the best-fit item
                if best_item is None:
                    best_item = item
                    break
                # (1.2) this is not the first, however, with better-fit width
                elif item.width > best_item.height:
                    best_item = item
                    break
                # (1.3) the width of this item is not better, break
                elif item.width <= best_item.height:
                    break
            elif item.height <= gap_w and gap_y + item.width <= self.height:
                # (2) this condition happens only when these is a item j satisfying w_j > gap_w >= h_j,
                # otherwise, scenario (1.1) will terminate the procedure
                if best_item is None:
                    best_item = item
                elif item.height > best_item.height:
                    best_item = item

        if best_item is not None:
            if best_item.width > gap_w:
                best_item = best_item._replace(width=best_item.height, height=best_item.width)
        return best_item, index

    def pack_an_item(self, item, **kwargs):
        """
        :param item Item(id width height)
        """
        policy = kwargs.get("policy")
        left = True  # left = True if packed left most
        gap_x, gap_y, gap_w = self.gap

        left_height = self.skyline[gap_x - 1] if gap_x > 0 else self.height
        right_height = self.skyline[gap_x + gap_w] if gap_x + gap_w < self.width else self.height
        if policy == 'tallest' and right_height > left_height:
            left = False
        if policy == 'shortest' and right_height < left_height:
            left = False

        if left:
            cor = Corner(id=item.id, x=gap_x, y=gap_y, w=item.width, h=item.height)
            self.skyline[gap_x: gap_x + item.width] += item.height
        else:
            x = gap_x + gap_w - item.width
            cor = Corner(id=item.id, x=x, y=gap_y, w=item.width, h=item.height)
            self.skyline[x: x + item.width] += item.height
        return cor

    def set_gap(self):
        y = min(self.skyline)
        if y == self.height:
            self.gap = None
            return
        collection = []
        for i, s in enumerate(self.skyline):
            if s == y:
                collection.append(i)
                continue
            if collection:
                break
        x, width = collection[0], collection[-1] - collection[0] + 1
        self.gap = (x, y, width)

    def raise_gap(self):
        """

        :return:
        """
        gap_x, gap_y, gap_w = self.gap
        if gap_x == 0:
            left = self.height
        else:
            left = self.skyline[gap_x - 1]
        if gap_x + gap_w == self.width:
            right = self.height
        else:
            right = self.skyline[gap_x + gap_w]

        self.skyline[gap_x: gap_x + gap_w] = min(left, right)
        self.set_gap()

    def further_optimize(self):
        pass

    def pack_for_a_bin(self, **kwargs) -> List[Corner]:
        """
        given items and a bin, pack item until all items are packed or the bin cannot accommodate any items
        :return 返回布局和剩余工件
        """
        items = kwargs.get("items")
        policy = kwargs.get("policy")
        # initialize skyline and gap for each bin
        self.skyline = np.zeros(self.width, dtype=int)
        self.gap = (0, 0, self.width)  # to represent a gap (x, y, w): (x, y): the leftmost point, w: its width
        cur = Results()
        cur.h = 0

        while not self.is_terminate:
            # 2.1 select an item that can be packed into the lowest gap
            best_fit_item, index = self.find_best_fit_item(items=items)

            # 2.2 pack the item(if any) amd update loyout
            if best_fit_item is not None:
                # get the position of this item
                corner = self.pack_an_item(best_fit_item, policy=policy)
                cur.append(corner)
                self.set_gap()  # get the lowest gap
                items.pop(index)  # remove best_fit_item
                cur.h = max(cur.h, corner.y + corner.h)
            else:
                self.raise_gap()  # raise gap并返回当前最低gap

        if self.is_further_optimize:
            self.further_optimize()
        return cur

    def _packing(self, **kwargs) -> List[Corner]:
        """

        :param kwargs:
        :return: a list of corner
        """
        self.items_by_policy = kwargs.get("items")
        policy = kwargs.get("policy")

        cur = self.pack_for_a_bin(items=self.items_by_policy, policy=policy)

        return cur

    @staticmethod
    def select_schedule_by_policy(res):
        return min(res, key=lambda x: x.h)

    def packing(self):
        items = self.preprocessing_for_items()
        res = []
        for policy in ['leftmost', 'tallest', 'smallest']:
            _items = items.copy()
            cur = self._packing(items=_items, policy=policy)
            res.append(cur)
        self.results = self.select_schedule_by_policy(res)

        return self.results


class BestFitBin(BestFitStrip):
    """
    adopt the best-fit to Bin Pakcing Problem
    Inputs:
    items = {item_id: Item(id width height)} -> dict
    width -> int (float)
    height -> int (float)

    Outputs: :return:
            self.results = {bin_id: [Corner(id= x= y= width= height=),...] list[<class Corner>]}

    # items = {item_id: Item(id=item_id, width=width, height=height)}
    items = {1: Item(id=1, width=1, height=3), 2: Item(id=2, width=2, height=3)}
    width = 10
    height = 10
    bl = BestFitBin(items, height)
    bl.packing()

    """

    def __init__(self, items, width, height, *args, **kwargs):
        super().__init__(items, width, height, *args, **kwargs)

    def _packing(self, **kwargs) -> Dict[int, List]:
        self.items_by_policy = kwargs.get("items")
        policy = kwargs.get("policy")

        schedule = {}
        k = 0  # number of bins
        while self.items_by_policy:
            k += 1
            cur = self.pack_for_a_bin(
                items=self.items_by_policy, policy=policy)
            schedule[k] = cur
        return schedule

    def select_schedule_by_policy(self, schedule):
        return min(schedule, key=lambda x: len(x))


class EfficientBestFitStrip(BestFitStrip):
    """
    idea：based on 'best-fit'
    (1)each gap is represented by (x y width), gaps are stored in minimum heap
        (sort by y) and double-linked list (sort by x)
    (2)each item and its rotated duplication (if item.width != item.height) are stored in a balanced binary tree

    inputs:
    items = {item_id: Item(id width height)} -> dict
    width -> int (float)
    height -> int (float)

    outputs: :return:
          bl.results = [Corner(id= x= y= width= height=),...] list[<class Corner>]

    # items = {item_id: Item(id=item_id, width=width, height=height)}
    items = {1: Item(id=1, width=1, height=3), 2: Item(id=2, width=2, height=3)}
    width = 10
    bl = EfficientBestFitStrip(items, width)
    bl.packing()

    """

    def __init__(self, items, width, height=INF, *args, **kwargs):
        self.bbs = None
        self.linked_list, self.heap = None, None
        super().__init__(items, width, height, *args, **kwargs)

    def _init(self):
        pass

    def _init_segments(self, inplace=False):
        # initialize linked list and heap
        node = LinkedNode(key=Segment(0, 0, self.width))
        heap = MinHeap()  # initialize min-heap
        heap.push(node)

        linked_list = DoubleLinkList()
        linked_list.insert(0, node)
        linked_list.head.key = Segment(0, self.height, 0)
        linked_list.tail.key = Segment(self.width, self.height, 0)

        if inplace:
            self.linked_list, self.heap = linked_list, heap
        return linked_list, heap

    def _init_items(self):
        bbs = BalancedBinaryTree()
        for item in self.items.values():
            if item.width <= self.width and item.height <= self.height:
                bbs.insert(key=(item.width, item.height, item.id), value=item)

            if item.width != item.height and item.height <= self.width and item.width <= self.height:
                _item = item._replace(width=item.height, height=item.width)
                bbs.insert(key=(item.height, item.width, item.id),
                           value=_item)
        return bbs

    @property
    def is_terminate(self):
        """
        termination condition
        (1) all items have been packed
        (2) height is limited and not available space
        :return:
        """
        if self.bbs.root is None or self.heap.empty():  # 如果树空了终止
            return True
        return False

    def further_optimize(self):
        pass

    def find_best_fit_item(self, *args, **kwargs):
        """
        find the best fit item with largest width being less than the seg,
        breaking the tie with larger height
        :return:
        """
        seg = kwargs.get("seg")
        item = [0, 0, None]
        w, h = seg.width, self.height - seg.y

        def search(node):
            if node is None:
                return
            if node.key.w > w:
                search(node.left)
            elif node.key.h > h:
                search(node.left)
                search(node.right)
            else:
                if [node.key.w, node.key.h] > item:
                    item[:] = node.key.w, node.key.h, node.key.id
                search(node.right)

        tree_node = self.bbs.root
        search(tree_node)

        if item[2] is None:
            return None
        return tree_node.value._replace(id=item[2], width=item[0], height=item[1])

    def raise_gap(self):
        """

        :return:
        """

        node = self.heap.top()
        prior_seg_x, prior_seg_y, prior_seg_w = node.prior.key
        next_seg_x, next_seg_y, next_seg_w = node.next.key
        seg_x, seg_y, seg_w = node.key
        if prior_seg_x + prior_seg_w == seg_x:
            height = prior_seg_y
        else:
            height = self.height
        if seg_x + seg_w == next_seg_x:
            height = min(height, next_seg_y)
        else:
            height = min(height, self.height)

        dummy_item = self.bbs.root.value._replace(id=-1, width=seg_w, height=height - seg_y)
        self.pack_an_item(dummy_item, x=seg_x)

    def pack_an_item(self, item, *args, **kwargs):
        x = kwargs.get("x")

        node = self.heap.top()  # segment with smallest y without popping it from heap
        seg = node.key
        seg_x, seg_y, seg_w = seg.x, seg.y, seg.w

        new_seg_x, new_seg_y, new_seg_w = x, seg_y + item.height, item.width
        new_node = LinkedNode(key=Segment(x, seg_y + item.height, item.width))

        if new_seg_y == self.height:
            self.heap.delete(node)
            self.linked_list.pop_node(node)
        else:
            self.heap.replace(node, new_node)
            self.linked_list.replace(node, new_node)
        assert self.heap.size == self.linked_list.size
        left = right = True
        if x > seg_x:  # 左侧有空隙
            low_node = LinkedNode(key=Segment(seg_x, seg_y, x - seg_x))
            self.heap.push(low_node)
            self.linked_list.insert_after(node.prior, low_node)
            left = False
        elif x + item.width < seg_x + seg_w:  # 右侧有空隙
            low_node = LinkedNode(key=Segment(new_seg_x + new_seg_w, seg_y,
                                              seg_x + seg_w - new_seg_x - new_seg_w))
            self.heap.push(low_node)
            self.linked_list.insert_before(node.next, low_node)
            right = False
        else:
            left = right = True

        prior_seg_x, prior_seg_y, prior_seg_w = node.prior.key.x, node.prior.key.y, node.prior.key.w
        if left:  # leftmost
            if new_seg_y == prior_seg_y != self.height and new_seg_x == prior_seg_x + prior_seg_w:
                new_prior_seg_x, new_prior_seg_y, new_prior_seg_w = \
                    new_node.prior.key.x, new_node.prior.key.y, new_node.prior.key.w
                merge_node = LinkedNode(key=Segment(new_prior_seg_x, new_prior_seg_y,
                                                    new_prior_seg_w + new_seg_w))
                self.heap.replace(new_node.prior, merge_node)
                self.linked_list.replace(new_node.prior, merge_node)
                self.heap.delete(new_node)
                self.linked_list.pop_node(new_node)
                new_node = merge_node

        new_seg_x, new_seg_y, new_seg_w = new_node.key.x, new_node.key.y, new_node.key.w
        next_seg_x, next_seg_y, next_seg_w = node.next.key.x, node.next.key.y, node.next.key.w
        if right:
            if new_seg_y == next_seg_y != self.height and new_seg_x + new_seg_w == next_seg_x:
                new_next_seg_x, new_next_seg_y, new_next_seg_w = \
                    new_node.next.key.x, new_node.next.key.y, new_node.next.key.w
                merge_node = LinkedNode(key=Segment(new_seg_x, new_seg_y,
                                                    new_seg_w + new_next_seg_w))
                self.heap.replace(new_node.next, merge_node)
                self.linked_list.replace(new_node.next, merge_node)
                self.heap.delete(new_node)
                self.linked_list.pop_node(new_node)
                new_node = merge_node
        return new_node

    def pack_best_fit_item(self, item, policy):
        """

        :param item:
        :param policy:
        :return:
        """
        node = self.heap.top()  # 最小的gap
        seg = node.key
        left = True if node.prior.key.y >= node.next.key.y else False  # 左边更高
        if policy == "leftmost":
            x = seg.x
        elif policy == "tallest":
            x = seg.x if left else seg.x + seg.width - item.width
        else:
            x = seg.x if not left else seg.x + seg.width - item.width

        self.pack_an_item(item, x=x)
        return x, seg.y

    def update_items_info(self, item):
        """

        :param item:
        :return:
        """
        self.bbs.delete((item.width, item.height, item.id))
        if item.height != item.width and item.height <= self.width and item.width <= self.height:
            self.bbs.delete((item.height, item.width, item.id))

    def pack_for_a_bin(self, **kwargs):
        """

        """
        policy = kwargs.get("policy")
        # for each bin, initialize linked list and heap
        self.linked_list, self.heap = self._init_segments()
        cur = Results()
        cur.h = 0

        # 循环放置直到满足终止条件
        while not self.is_terminate:
            node = self.heap.top()  # segment with smallest y without popping it from heap
            # find the best-fit item
            item = self.find_best_fit_item(seg=node.key)
            if item is None:  # cannot find the best-fit item, raise the gap
                self.raise_gap()
            else:
                x, y = self.pack_best_fit_item(item, policy)  # 放置并更新最小堆和双向链表
                self.update_items_info(item)  # 更新二叉搜索树

                cur.append(Corner(id=item.id, x=x, y=y, w=item.width, h=item.height))
                cur.h = max(cur.h, y + item.height)

        if self.is_further_optimize:
            self.further_optimize()
        return cur

    def _packing(self, **kwargs):
        policy = kwargs.get("policy")

        # 每次装完箱子bbs会自动更新,
        cur = self.pack_for_a_bin(policy=policy)
        return cur

    def packing(self):
        res = []
        for policy in ['leftmost', 'tallest', 'smallest']:
            self.bbs = self._init_items()
            cur = self._packing(policy=policy)
            res.append(cur)
        self.results = self.select_schedule_by_policy(res)
        return self.results


class EfficientBestFitBin(EfficientBestFitStrip):
    """

    # items = {item_id: Item(id=item_id, width=width, height=height)}
    items = {1: Item(id=1, width=1, height=3), 2: Item(id=2, width=2, height=3)}
    width = 10
    height = 10
    bl = EfficientBestFitBin(items, width, height)
    bl.packing()

    """

    def __init__(self, items, width, height, *args, **kwargs):
        super().__init__(items, width, height, *args, **kwargs)

    def _packing(self, **kwargs):
        policy = kwargs.get("policy")
        schedule = {}
        k = 0
        while self.bbs.root is not None:  # 还有工件
            k += 1
            cur = self.pack_for_a_bin(policy=policy)
            schedule[k] = cur
        return schedule

    def select_schedule_by_policy(self, res):
        return min(res, key=lambda x: len(x))


class BestFitPackStrip(EfficientBestFitStrip):
    """
    idea:
    (1)each gap is represented by (x y width), gaps are stored in minimum heap
        (sort by y) and double-linked list (sort by x)
    (2)each item is selected in the current step by their fitness

    Inputs:
    items = {item_id: Item(id width height)} -> dict
    width -> int (float)
    height -> int (float)

    Outputs: :return:
          self.results = [Corner(id= x= y= width= height=),...] list[<class Corner>]

    # items = {item_id: Item(id=item_id, width=width, height=height)}
    items = {1: Item(id=1, width=1, height=3), 2: Item(id=2, width=2, height=3)}
    width = 10
    bl = BestFitPackStrip(items, width)
    bl.packing()

    """

    def __init__(self, items, width, height=INF, *args, **kwargs):
        super().__init__(items, width, height, *args, **kwargs)
        self.packed_id = set()  # packed item id

    def _init(self):

        self._init_items()

    def _init_items(self):
        # s1 {(width, height): [index] } 记录特定item在原序列中的位置
        # s1 以item (width, height)作为字典key值，以便在需要查找特定item时可以直接查找
        self.s1 = defaultdict(Deque)  # 双向链表添加和删除第一个元素的时间复杂度都为O(1)

        # {index: [item, _item]}  原序列中的位置对应的两个item
        self.all_items = {}  # 该列表存储所有item及其旋转90°后的item(如果两个item的宽度和高度不等)

        self.id_to_pos = {}  # item id以及其在原序列中的位置
        for index, item in enumerate(self.items.values()):
            self.all_items[index] = []
            if item.width <= self.width and item.height <= self.height:
                self.all_items[index].append(item)
                self.s1[item.width, item.height].append(index)
            if self.height >= item.width != item.height <= self.width:
                self.all_items[index].append(item._replace(width=item.height, height=item.width))
                self.s1[item.height, item.width].append(index)
            self.id_to_pos[item.id] = index
        assert len(self.id_to_pos) == len(self.items), "输入items的id不应该相同"

        _items = [item for items in self.all_items.values() for item in items]
        # s2按照item宽度升序排序(相同宽度按高度升序)
        # tree2记录给定任意给定两个s2中的区间位置[c, d]之间的最小索引值(当找到多个得分相同的item
        # 最小的索引即在原序列中位置最靠前的)
        # id_to_pos2表示指定id和方向的item在s2中的位置(方便在O(1)时间内找到s2中的位置以便更新tree2)
        self.s2 = sorted(_items, key=lambda x: (x.width, x.height))
        self.tree2 = IntervalTree([self.id_to_pos[item.id] for item in self.s2])

        # {(id, width): pos}  根据item id和width 定位到 其在s2中的索引
        self.id_to_pos2 = {(item.id, item.width): index for index, item in enumerate(self.s2)}

        # s3按照item高度升序排序(相同高度按宽度升序)
        self.s3 = sorted(_items, key=lambda x: (x.height, x.width))
        self.tree3 = IntervalTree([self.id_to_pos[item.id] for item in self.s3])
        self.id_to_pos3 = {(item.id, item.width): index for index, item in enumerate(self.s3)}

    @property
    def is_terminate(self):
        if self.heap.empty():  # 没有放置的位置
            return True
        if not self.s1:
            return True
        return False

    def pop_item_from_s1(self, w, h):
        self.s1[w, h].popleft()
        if self.s1[w, h].empty():
            self.s1.pop((w, h))

    def update_s1(self, w, h):
        # 删除item = (w, h)及其旋转副本(如果存在)在链表中的位置
        self.pop_item_from_s1(w, h)
        if w != h and (h, w) in self.s1:
            self.pop_item_from_s1(h, w)

    @staticmethod
    def satisfy1(sequence, pos, w, h):
        if sequence[pos].width == w:
            return True
        return False

    @staticmethod
    def to_left1(sequence, pos, w, h):
        if sequence[pos].width > w:
            return True
        return False

    @staticmethod
    def satisfy2(sequence, pos, w, h):
        if sequence[pos].width == w and sequence[pos].height <= h:
            return True
        return False

    @staticmethod
    def to_left2(sequence, pos, w, h):
        if sequence[pos].width > w or (sequence[pos].width == w and sequence[pos].height > h):
            return True
        return False

    @staticmethod
    def satisfy3(sequence, pos, w, h):
        if sequence[pos].height == h and sequence[pos].width <= w:
            return True
        return False

    @staticmethod
    def to_left3(sequence, pos, w, h):
        if sequence[pos].height > h or (sequence[pos].height == h and sequence[pos].width > w):
            return True
        return False

    @staticmethod
    def search_index_in_sequence(sequence, w, h, to_left, satisfy):
        """
        搜索sequence中满足函数satisfy要求的元素的起止位置，若不存在返回(-1, -1)
        满足要求的元素一定是连续的
        :param sequence:
        :param w:
        :param h:
        :param to_left: to_left(sequence, pos, w, h) 判断满足要求的元素在当前元素pos左侧(不包括当前元素)
        :param satisfy:
        :return:
        """

        def search(left=True):
            lo, hi = 0, len(sequence)
            while lo < hi:
                mid = lo + (hi - lo) // 2
                if to_left(sequence, mid, w, h) or (left and satisfy(sequence, mid, w, h)):
                    hi = mid
                else:
                    lo = mid + 1
            return lo

        left_index = search()
        if left_index == len(sequence) or not satisfy(sequence, left_index, w, h):
            return -1, -1
        right_index = search(left=False) - 1
        return left_index, right_index

    def get_item_by_width(self, index, w):
        # 通过在原序列中的索引与其与箱子width平行的边的长度寻找对应的item
        if self.all_items[index][0].width == w:
            return self.all_items[index][0]
        return self.all_items[index][1]

    def get_item_by_height(self, index, h):
        # 通过在原序列中的索引与其与箱子height平行的边的长度寻找对应的item
        if self.all_items[index][0].height == h:
            return self.all_items[index][0]
        return self.all_items[index][1]

    def find_specific_item(self, w, h):
        if (w, h) in self.s1:
            index = self.s1[w, h].get_head()  # 返回对应item在原序列中的索引
            item = self.get_item_by_width(index, w)
            return item
        return None

    def find_best_item(self, node, seg, x):
        seg_y, seg_w = seg.y, seg.w
        prior_seg_y = node.prior.key.y
        next_seg_y = node.next.key.y
        if prior_seg_y == next_seg_y:  # case 1: s.lh = s.rh
            # 此类情况fitness只可能取值3, 1, 0
            # 是否存在fitness == 3的item，同时更新s1
            w, h = seg_w, prior_seg_y - seg_y
            item = self.find_specific_item(w, h)
            if item is not None:
                return item, x
        else:  # case 2: s.lh ！= s.rh
            # fitness = 2, 1, 0
            # 是否存在fitness=2的item，返回找到的第一个
            w, lh, rh = seg_w, prior_seg_y - seg_y, next_seg_y - seg_y
            l_item = self.find_specific_item(w, lh)
            r_item = self.find_specific_item(w, rh)
            if l_item is not None and r_item is not None:
                if self.id_to_pos[l_item.id] <= self.id_to_pos[r_item.id]:
                    return l_item, x
                else:
                    return r_item, x
            elif l_item is not None:
                return l_item, x
            elif r_item is not None:
                return r_item, x
        return None, x

    def get_item_with_width(self, w, **kwargs):
        """
        在self.s2中找到width=w的item中index最靠前的一个
        """
        min_pos, max_pos = self.search_index_in_sequence(
            self.s2, w, INF, self.to_left1, self.satisfy1)
        r_index = self.tree2.find_min(min_pos, max_pos)  # 找到元素中最小的id
        return r_index

    def search_s4_item(self, w, h):
        """
        搜索self.s2中最后一个满足item.width <= w的item_id:
        :param w:
        :param h:
        :return:
        """
        index = -1
        if self.s2[-1].width <= w:
            index = len(self.s2) - 1
        if index == -1:
            left, right = 0, len(self.s2) - 1
            while left < right:
                mid = left + (right - left) // 2
                if not self.s2[mid].width <= w:
                    right = mid
                else:
                    left = mid + 1
            index = left - 1

        if index == -1:  # 不存在
            return None

        r_index = self.tree2.find_min(0, index)

        if r_index == INF:
            return None
        if self.all_items[r_index][0].width <= w:
            return self.all_items[r_index][0]
        return self.all_items[r_index][1]

    def find_second_item(self, node, seg, x):
        seg_x, seg_y, seg_w = seg.x, seg.y, seg.w
        # case 3: 存在fitness = 1的item 取最小的id
        item_index, item = INF, None
        # case 3.1 寻找是否存在item.w = seg.w且item.h <= self.h - seg.y的item,若存在,找到id最小的一个
        r_index = self.get_item_with_width(seg_w, h=self.height - seg_y)
        if r_index < item_index:
            item_index, item = r_index, self.get_item_by_width(r_index, seg_w)

        # case 3.2 寻找是否存在item.h = node.prior.key.y and item.w <= seg.w的item
        # case 3.3 寻找是否存在item.h = node.right.key.y and item.w <= seg.w的item
        prior_seg_x, prior_seg_y, prior_seg_w = node.prior.key.x, node.prior.key.y, node.prior.key.w
        next_seg_x, next_seg_y, next_seg_w = node.next.key.x, node.next.key.y, node.next.key.w
        for h in [prior_seg_y - seg_y, next_seg_y - seg_y]:
            min_pos, max_pos = self.search_index_in_sequence(self.s3, seg_w, h, self.to_left3, self.satisfy3)
            r_index = self.tree3.find_min(min_pos, max_pos)
            if r_index < item_index:
                item_id, item = r_index, self.get_item_by_height(r_index, h)
        if item_index < INF:
            if item.height == next_seg_y:
                x = seg_x + seg_w - item.width
            return item, x
        return None, x

    def find_third_item(self, node, seg, x):
        seg_x, seg_y, seg_w = seg.x, seg.y, seg.w
        # case 4: 找到fitness = 0的item
        item = self.search_s4_item(seg_w, self.height - seg_y)

        if item is not None:
            prior_seg_y = node.prior.key.y
            next_seg_y = node.next.key.y
            if prior_seg_y < next_seg_y:
                x = seg_x + seg_w - item.width
        return item, x

    def find_best_fit_item(self, *args, **kwargs):
        node = kwargs.get("node")
        seg = node.key
        x = seg.x  # seg: (x, y, w)

        # step 1: 判断是否存在fitness = 3 or 2的item
        item, x = self.find_best_item(node, seg, x)
        if item is not None:
            return item, x

        # step 2: 判断是否存在fitness = 1的item
        item, x = self.find_second_item(node, seg, x)
        if item is not None:
            return item, x

        # step 3: 判断是否存在fitness = 0的item
        item, x = self.find_third_item(node, seg, x)
        if item is not None:
            return item, x

        return None, x

    def raise_gap(self):
        node = self.heap.top()
        prior_seg_x, prior_seg_y, prior_seg_w = node.prior.key.x, node.prior.key.y, node.prior.key.w
        next_seg_x, next_seg_y, next_seg_w = node.next.key.x, node.next.key.y, node.next.key.w
        seg_x, seg_y, seg_w = node.key.x, node.key.y, node.key.w
        if prior_seg_x + prior_seg_w == seg_x:
            height = prior_seg_y
        else:
            height = self.height
        if seg_x + seg_w == next_seg_x:
            height = min(height, next_seg_y)
        else:
            height = min(height, self.height)

        dummy_item = self.s2[0]._replace(id=0, width=seg_w, height=height - seg_y)

        self.pack_an_item(dummy_item, x=seg_x)

    def update_items_info(self, item):
        """
        更新s1 s2 s3
        :param item:
        :return:
        """
        self.packed_id.add(item.id)

        # update s1
        # 在存储元素的s1中删除item及其旋转后的副本(如果存在的话),s2和s3不需要更新
        # 如果双向链表为空，还需删除对应的字典key值
        w, h = item.width, item.height

        self.update_s1(w, h)

        # s2, s3无需更新

        # update tree2, tree3
        # 主要更新s2中对应区间位置[c, d]内id的最小值(先将已经放置的id位置置为inf,若item存在旋转后的副本,则需要删除两个位置)
        pos = self.id_to_pos2[item.id, item.width]
        self.tree2.delete(pos)
        if item.width != item.height and \
                item.width <= self.height and item.height <= self.width:
            pos = self.id_to_pos2[item.id, item.height]
            self.tree2.delete(pos)

        pos = self.id_to_pos3[item.id, item.width]
        self.tree3.delete(pos)
        if item.width != item.height and \
                item.width <= self.height and item.height <= self.width:
            pos = self.id_to_pos3[item.id, item.height]
            self.tree3.delete(pos)

    def _pack_for_a_bin(self):
        cur = Results()
        cur.h = 0
        while not self.is_terminate:
            node = self.heap.top()
            y = node.key.y  # 最低gap的高度
            # 返回寻找到的最好的item(得分最高，多个得分相同则在原序列中最靠前的一个)及其放置的x位置
            item, x = self.find_best_fit_item(node=node)
            if item is None:
                self.raise_gap()
            else:
                self.pack_an_item(item, x=x)
                self.update_items_info(item)

                cur.append(Corner(id=item.id, x=x, y=y, w=item.width, h=item.height))
                cur.h = max(cur.h, y + item.height)

        if self.is_further_optimize:
            self.further_optimize()
        return cur

    def pack_for_a_bin(self, linked_list=None, heap=None, **kwargs):

        if linked_list is None or heap is None:
            self.linked_list, self.heap = self._init_segments()
        else:
            self.linked_list = linked_list
            self.heap = heap

        cur = self._pack_for_a_bin()
        return cur

    def _packing(self, **kwargs):
        cur = self.pack_for_a_bin()
        return cur

    def packing(self, **kwargs):
        batch_limit = kwargs.get("batch_limit", INF)
        self.results = self._packing(batch_limit=batch_limit)
        return self.results


class BestFitPackBin(BestFitPackStrip):
    """
    思想:
    (1)每个gap由(x y width)表示，且由最小堆(以y排序)和双向链表(以x排序)来存储所有gap
    (2)每个item在现在最低的gap上如果放进去则与当前gap的完美贴边数称之为fitness
       如果存在多个fitness则选择原输入序列中最靠前的一个

    输入:
    items = {item_id: Item(id width height)} -> dict
    width -> int (float)
    height -> int (float)

    输出: :return:
          self.results = [Corner(id= x= y= width= height=),...] list[<class Corner>]

    调用:
    from utility.items import get_2d_item
    Item = get_2d_item()
    # items = {item_id: Item(id=item_id, width=width, height=height)}
    items = {1: Item(id=1, width=1, height=3), 2: Item(id=2, width=2, height=3)}
    width = 10
    height = 10
    bl = BestFitPackBin(items, width, height)
    bl.packing()

    """

    def __init__(self, items=None, width=None, height=None, *args, **kwargs):
        super().__init__(items, width, height, *args, **kwargs)

    def search_s4_item(self, w, h):
        """
        搜索self.all_items中第一个满足item.width <= w and item.height <= h的item_id:
        :param w:
        :param h:
        :return:
        """
        for items in self.all_items.values():
            for item in items:
                if item.width <= w and item.height <= h and item.id not in self.packed_id:
                    return item
        return None

    def get_item_with_width(self, w, **kwargs):
        """
        在self.s2中找到width=w且height<=h的item中index最靠前的一个
        """
        h = kwargs.get("h")
        min_pos, max_pos = self.search_index_in_sequence(self.s2, w, h, self.to_left2, self.satisfy2)
        r_index = self.tree2.find_min(min_pos, max_pos)  # 找到元素中最小的id
        return r_index

    def _packing(self, **kwargs):
        batch_limit = kwargs.get("batch_limit", INF)
        assert batch_limit >= 1
        schedule = {}
        k = 0
        while self.s1 and k < batch_limit:
            k += 1
            schedule[k] = self.pack_for_a_bin()
        return schedule


class BestFitFirst(BestFitPackBin):
    def __init__(self, items, width, height, *args, **kwargs):
        super(BestFitFirst, self).__init__(items, width, height, *args, **kwargs)
        self.copy_items = items.copy()

    def _init_items(self):
        pass

    def _pack_for_a_bin(self):
        pattern = []
        for item in self.copy_items.values():
            heap = self.heap.copy()
            linked_list = copy.deepcopy(self.linked_list)
            while not self.heap.empty():  # 表示有可能放置的位置
                node = self.heap.top()
                if node.key.w >= item.width and node.key.y + item.height <= self.height:
                    x, y = node.key.x, node.key.y
                    corner = Corner(id=item.id, x=x, y=y, w=item.width, h=item.height)
                    pattern.append(corner)

                    self.pack_an_item(item, x=x)
                    break
                else:
                    self.raise_gap()
            else:
                self.heap = heap
                self.linked_list = linked_list

        for corner in pattern:
            self.copy_items.pop(corner.id)
        return pattern

    def _packing(self, **kwargs):
        batch_limit = kwargs.get("batch_limit", INF)
        assert batch_limit >= 1
        schedule = {}
        k = 0
        while len(self.copy_items) > 0 and k < batch_limit:
            k += 1
            schedule[k] = self.pack_for_a_bin()
        return schedule

    def raise_gap(self):
        node = self.heap.top()
        prior_seg_x, prior_seg_y, prior_seg_w = node.prior.key.x, node.prior.key.y, node.prior.key.w
        next_seg_x, next_seg_y, next_seg_w = node.next.key.x, node.next.key.y, node.next.key.w
        seg_x, seg_y, seg_w = node.key.x, node.key.y, node.key.w
        if prior_seg_x + prior_seg_w == seg_x:
            height = prior_seg_y
        else:
            height = self.height
        if seg_x + seg_w == next_seg_x:
            height = min(height, next_seg_y)
        else:
            height = min(height, self.height)

        an_item = list(self.copy_items.values())[0]
        dummy_item = an_item._replace(id=0, width=seg_w, height=height - seg_y)

        self.pack_an_item(dummy_item, x=seg_x)


class COA:
    def __init__(self, items, width, height, per=0.2, lb=10, ub=20, **kwargs):
        # basic inputs
        self.items = items
        self.width = width
        self.height = height

        # algorithm-assist parameters
        spaces = kwargs.get("spaces", None)
        if spaces is None:
            self.spaces = [(0, 0, self.width, self.height)]
        self.results = []

        # algorithm-control
        self.per, self.lb, self.ub = per, lb, ub

    @staticmethod
    def get_corner(item, space):
        """

        :param item:
        :param space:
        :return:
        """

        def get_all_corners(item_id, item_w, item_h):
            if item_w <= sw and item_h <= sh:
                corners.append((item_id, sx, sy, item_w, item_h, space))
                if item_w < sw:
                    corners.append((item_id, sx + sw - item_w, sy, item_w, item_h, space))
                if item_h < sh:
                    corners.append((item_id, sx, sy + sh - item_h, item_w, item_h, space))
                if item_w < sw and item_h < sh:
                    corners.append((item_id, sx + sw - item_w, sy + sh - item_h, item_w, item_h, space))

        corners = []
        sx, sy, sw, sh = space
        w, h = item.width, item.height
        get_all_corners(item.id, w, h)

        if w == h:
            return corners

        get_all_corners(item.id, h, w)

        return corners

    @staticmethod
    def is_inserted(r, o):
        rx, ry, rw, rh = r
        ox, oy, ow, oh = o
        return max(rx - ox - ow, ox - rx - rw, ry - oy - oh, oy - ry - rh) < 0

    def update_spaces(self, corner, spaces, inplace=False):
        """

        :param corner:
        :param spaces:
        :param inplace:  whether spaces is updated
        :return:
        """
        if not inplace:
            spaces = spaces.copy()

        cx, cy, cw, ch, sp = corner[1:]

        spx, spy, spw, sph = sp
        sub_spaces = []
        del_index = []

        if spy + sph > cy + ch:
            sub_spaces.append((spx, cy + ch, spw, spy + sph - cy - ch))
        elif cy > spy:
            sub_spaces.append((spx, spy, spw, cy - spy))

        if spx + spw > cx + cw:
            sub_spaces.append((cx + cw, spy, spx + spw - cx - cw, sph))
        elif cx > spx:
            sub_spaces.append((spx, spy, cx - spx, sph))

        pos = (cx, cy, cw, ch)
        for ind, space in enumerate(spaces):
            if not self.is_inserted(pos, space):
                continue

            if sp == space:
                del_index.append(ind)
                continue

            sx, sy, sw, sh = space
            if cx > sx:
                sub_spaces.append((sx, sp, cx - sx, sh))

        if not inplace:
            return spaces

    def get_score(self, corner: Tuple, spaces: List[Tuple], results: List[Corner]):
        """

        :param corner: corner = (item_id, x, y, w, h, space), space = (x, y, w, h)
        :param spaces: [(x, y, w, h),...]
        :param results:
        :return:
        """
        score = []
        space = corner[-1]

        cx, cy, cw, ch = corner[1:5]
        sx, sy, sw, sh = space
        num_touched = [cx == sx, cy == sy, cx + cw == sx + sw, cy + ch == sy + sh].count(True)

        # todo: update spaces

        count = 0

    def get_best_corners(self, items, spaces: List[Tuple], results: List[Corner]):
        """

        :param items:
        :param spaces:
        :param results:
        :return:
        """
        corners = []

        scores_of_items = {}
        for item in items.values():
            w, h = (item.width, item.height) if item.width >= item.height else (item.height, item.width)
            if (w, h) in scores_of_items:
                # todo
                continue

            for space in spaces:
                cors = self.get_corner(item, space)
                if not cors:
                    continue

                for sc in cors:
                    pass

        return corners

    def packing(self):
        if not self.spaces:
            return

        items = self.items.copy()
        while True:
            # find n moves with largest corners
            corners = self.get_best_corners(items, self.spaces, self.results)


class RandomLS:
    def __init__(self, items, width, height, **kwargs):
        self.start_time = time.time()

        self.items = items
        self.width = width
        self.height = height

        self.time_limit = kwargs.get("time_limit", 2)
        self.n_iter = kwargs.get("n_iter", 100)

        self.results = None
        self.runtime = 0
        self.objVal = 0

    def get_sorting_rules(self):
        def sort_by_area(items):
            return sorted(items, key=lambda x: x[1].width * x[1].height, reverse=True)

        def sort_by_height(items):
            return sorted(items, key=lambda x: x[1].height, reverse=True)

        def sort_by_width(items):
            return sorted(items, key=lambda x: x[1].width, reverse=True)

        def sort_by_perimeter(items):
            return sorted(items, key=lambda x: x[1].width + x[1].height, reverse=True)

        rules = [sort_by_area, sort_by_width, sort_by_height, sort_by_perimeter]

        if self._get_sorting_rules() is not None:
            rules.extend(self._get_sorting_rules())

        return rules

    def _get_sorting_rules(self) -> List:
        pass

    def cal_obj(self, patterns):
        return len(patterns)

    def get_remaining_time(self):
        return max(0, self.time_limit - (time.time() - self.start_time))

    def final(self):
        self.runtime = time.time() - self.start_time

    def packing(self, **kwargs):
        n = len(self.items)

        rule_objs = []
        best_obj = float("inf")
        best_patterns = None
        item_list = self.items.items()
        for rule in self.get_sorting_rules():
            items = dict(rule(item_list))
            patterns = BestFitPackBin(items, self.width, self.height).packing(**kwargs)

            obj = self.cal_obj(patterns)
            rule_objs.append((rule, obj))

            if obj < best_obj:
                best_obj = obj
                best_patterns = patterns
        rule_objs.sort(key=lambda x: x[1])

        r = np.arange(n)

        terminated = False
        continuous_iter = 0
        while not terminated:
            for rule, cur_obj in rule_objs:
                items = rule(item_list)
                for _ in range(n):
                    pos1, pos2 = np.random.choice(r, 2, replace=False)
                    items_ = items.copy()
                    items_[pos1], items_[pos2] = items_[pos2], items_[pos1]
                    patterns = BestFitPackBin(dict(items_), self.width, self.height).packing(**kwargs)
                    obj = self.cal_obj(patterns)
                    if obj < cur_obj:
                        cur_obj = obj
                        items = items_

                    if obj < best_obj:
                        best_obj = obj
                        best_patterns = patterns
                        continuous_iter = 0
                    else:
                        continuous_iter += 1

                    if continuous_iter > self.n_iter or self.get_remaining_time() == 0:
                        terminated = True
                        break

                if terminated:
                    break

        self.results = best_patterns
        self.objVal = best_obj
        self.final()
        return best_patterns


if __name__ == '__main__':
    pass
