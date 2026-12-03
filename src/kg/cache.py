# Copyright (C) 2026 aba666aba
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# 本文件是中医药智能问答系统 (TCMAI) 的一部分，按 AGPL-3.0-or-later 分发。

"""知识图谱缓存：JSON 读写，不使用 pickle。

背景：原实现把 NetworkX 图 pickle 到 data/kg_cache.pkl。pickle 反序列化会执行
任意代码 —— 只要有人替换了缓存文件，下次启动加载图谱时就会中招。而缓存本身是
可以从 SQLite 知识库重建的派生数据，没有必要为了省几秒构建时间承担这个风险。

做法：
- 用 NetworkX 的 node_link_data / node_link_graph 序列化为 JSON；
- 写入先落临时文件再 os.replace，避免半截文件；
- 属性里出现不可 JSON 化的对象时**放弃缓存**（不退回 pickle），只记日志。
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

import networkx as nx

logger = logging.getLogger(__name__)

#: 缓存文件名（相对 data/ 目录）
CACHE_FILENAME = "kg_cache.json"
#: 旧版 pickle 缓存名。只用于日志提示，**绝不会被加载**。
LEGACY_PICKLE_FILENAME = "kg_cache.pkl"


def cache_path(data_dir: str | Path) -> Path:
    """返回给定数据目录下的缓存路径。"""
    return Path(data_dir) / CACHE_FILENAME


def load_graph(path: str | Path) -> Optional[nx.MultiDiGraph]:
    """从 JSON 缓存加载图谱；文件缺失/损坏/格式不符时返回 None。

    注意：这里**只读 JSON**。同目录下即使存在旧的 kg_cache.pkl 也不会被打开。
    """
    p = Path(path)
    if not p.is_file():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        graph = nx.node_link_graph(payload)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logger.warning("知识图谱缓存读取失败(将重新构建): %s", exc)
        return None
    if graph.number_of_nodes() == 0:
        logger.warning("知识图谱缓存为空(将重新构建)")
        return None
    return graph


def save_graph(path: str | Path, graph: nx.MultiDiGraph) -> bool:
    """把图谱写成 JSON 缓存；成功返回 True。

    属性里若有不可 JSON 序列化的值，直接放弃缓存并返回 False —— 宁可下次重建，
    也不退回 pickle。
    """
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    try:
        payload = nx.node_link_data(graph)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, p)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("知识图谱缓存写入失败(下次启动将重建): %s", exc)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return True

