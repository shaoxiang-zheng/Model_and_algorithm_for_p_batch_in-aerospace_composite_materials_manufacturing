#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @Time: 2022/6/16 1:56
# Author: Zheng Shaoxiang
# @Email: zhengsx95@163.com
# Description:
from collections import namedtuple


def can_accommodate(item_w, item_h, w, h):
    """
    一个矩形在可转动的前提下能否放入一个矩形
    :param item_w:
    :param item_h:
    :param w:
    :param h:
    :return:
    """
    return max(item_w, item_h) <= max(w, h) and min(item_w, item_h) <= min(w, h)


class SpaceBased:
    def __init__(self, w, h, spaces=None):
        self.w, self.h = w, h
        if spaces is None:
            spaces = [(0, 0, w, h)]
        self.spaces = spaces

        self.results = []

    def copy(self):
        sp = SpaceBased(self.w, self.h, spaces=self.spaces.copy())
        if len(self.results) > 0:
            sp.results = self.results.copy()
        return sp

    @staticmethod
    def is_inserted(corner, space):
        rx, ry, rw, rh = corner.x, corner.y, corner.w, corner.h
        ox, oy, ow, oh = space
        return max(rx - ox - ow, ox - rx - rw, ry - oy - oh, oy - ry - rh) < 0

    @staticmethod
    def get_dominated_subspace_index(spaces):
        """
        消除冗余的子空间,返回剩余子空间索引
        :param spaces:
        :return:
        """

        def dominated(sp1, sp2):
            spx, spy, spw, sph = sp1
            _spx, _spy, _spw, _sph = sp2
            if _spx <= spx < spx + spw <= _spx + _spw and \
                    _spy <= spy < spy + sph <= _spy + _sph:
                return True
            return False

        del_index = []

        for ind, space in enumerate(spaces):
            for _ind, _space in enumerate(spaces):
                if ind >= _ind:
                    continue

                if dominated(space, _space):
                    del_index.append(ind)
                elif dominated(_space, space):
                    del_index.append(_ind)
        return sorted(set(del_index), reverse=True)

    def find_left_most_space(self, w, h):
        """
        find a left most space for the current item w and h
        :param w:
        :param h:
        :return:
        """
        for space in sorted(self.spaces, key=lambda x: (x[1], x[0])):
            spx, spy, spw, sph = space
            if spw >= w and sph >= h:
                return space

    def renew_spaces(self, corner, spaces=None, inplace=False, add_item=False):
        """

        :param corner:
        :param spaces:
        :param inplace:
        :param add_item
        :return:
        """
        if spaces is None:
            spaces = self.spaces

        if not inplace:
            spaces = spaces.copy()

        sub_spaces = []
        del_index = []
        cx, cy, cw, ch = corner.x, corner.y, corner.w, corner.h
        for ind, space in enumerate(spaces):
            if not self.is_inserted(corner, space):
                continue

            spx, spy, spw, sph = space

            if spy + sph > cy + ch:
                sub_spaces.append((spx, cy + ch, spw, spy + sph - cy - ch))
            if cy > spy:
                sub_spaces.append((spx, spy, spw, cy - spy))

            if spx + spw > cx + cw:
                sub_spaces.append((cx + cw, spy, spx + spw - cx - cw, sph))
            if cx > spx:
                sub_spaces.append((spx, spy, cx - spx, sph))
            del_index.append(ind)

        for ind in reversed(del_index):
            spaces.pop(ind)
        spaces.extend(sub_spaces)

        del_index = self.get_dominated_subspace_index(spaces)
        for ind in del_index:
            spaces.pop(ind)

        if add_item:
            self.results.append(corner)

        if not inplace:
            return spaces


Corner = namedtuple("Corner", "id x y w h")


def get_item(*attr):
    Item = namedtuple("Item", [at for at in attr])
    return Item


def get_1d_item(*attr):
    attrs = ['id', 'width'] + list(attr)
    return get_item(*attrs)


def get_2d_item(*attr):
    return get_1d_item('height', *attr)


Item = get_2d_item()


def pack_item(item, pattern=None, width=None, height=None, inplace=False):
    """
    给定一个pattern(如为None则初始化为空),给定一个item 找到可容纳其的最左下角的位置
    返回一个拷贝后的布局(inplace=False)或修改原布局(inplace=True)
    当前基于best fit pack算法
    :param item:
    :param pattern:
    :param width:
    :param height:
    :param inplace:
    :return:
    """
    if pattern is None:
        assert width is not None and height is not None, "width and height have to be provided!"
        pattern = SpaceBased(width, height)

    fit_space = pattern.find_left_most_space(item[1], item[2])
    if fit_space is None:
        fit_space = pattern.find_left_most_space(item[2], item[1])
        if fit_space is None:
            return None
        else:
            iid, h, w = item[:3]
    else:
        iid, w, h = item[:3]

    x, y = fit_space[:2]
    corner = Corner(id=iid, x=x, y=y, w=w, h=h)

    if not inplace:
        pattern = pattern.copy()
    pattern.renew_spaces(corner, inplace=True, add_item=True)
    assert pattern is not None
    return pattern


if __name__ == '__main__':
    pass
