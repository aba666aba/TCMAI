# Copyright (C) 2026 aba666aba
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# 本文件是中医药智能问答系统 (TCMAI) 的一部分，按 AGPL-3.0-or-later 分发。

"""知识图谱缓存的离线测试。

核心是两条：
1. JSON 缓存能无损往返（节点/边/属性都不丢）；
2. 缓存读取路径里没有 pickle —— 这是本次改动的安全目的，必须有测试钉住，
   否则以后有人图省事把 pickle 加回来，没人会注意到。

注：这里用 tempfile 而不是 pytest 的 tmp_path。原因很实际 —— 某些机器上
C:/Users/<user>/AppData/Local/Temp/pytest-of-<user> 的 ACL 坏掉后，tmp_path
会在 setup 阶段直接 PermissionError，整套用例连跑都跑不起来；tempfile 不依赖
pytest 的 basetemp，能绕开这类环境问题。
"""

import inspect
import pickle
import tempfile
from pathlib import Path

import networkx as nx
import pytest

from kg import cache as kg_cache


@pytest.fixture()
def cache_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _sample_graph():
    g = nx.MultiDiGraph()
    g.add_node("herb:人参", kind="herb", name="人参", toxic=False)
    g.add_node("herb:甘草", kind="herb", name="甘草", toxic=False)
    g.add_edge("herb:人参", "herb:甘草", type="cooccur", weight=3)
    g.add_edge("herb:甘草", "herb:人参", type="incompatible_with", weight=1)
    return g


def test_roundtrip_keeps_nodes_edges_and_attrs(cache_dir):
    path = kg_cache.cache_path(cache_dir)
    original = _sample_graph()

    assert kg_cache.save_graph(path, original) is True
    loaded = kg_cache.load_graph(path)

    assert loaded is not None
    assert loaded.number_of_nodes() == original.number_of_nodes()
    assert loaded.number_of_edges() == original.number_of_edges()
    assert loaded.nodes["herb:人参"]["name"] == "人参"
    assert loaded.edges["herb:甘草", "herb:人参", 0]["type"] == "incompatible_with"


def test_cache_file_is_json_not_pickle(cache_dir):
    path = kg_cache.cache_path(cache_dir)
    kg_cache.save_graph(path, _sample_graph())
    assert path.read_text(encoding="utf-8").lstrip().startswith("{"), "缓存必须是 JSON 文本"


def test_legacy_pickle_is_never_loaded(cache_dir):
    """旧版 kg_cache.pkl 即使存在也不该被读取。"""
    legacy = cache_dir / kg_cache.LEGACY_PICKLE_FILENAME
    with open(legacy, "wb") as f:
        pickle.dump(_sample_graph(), f)

    assert kg_cache.load_graph(kg_cache.cache_path(cache_dir)) is None


def test_cache_module_does_not_import_pickle():
    source = inspect.getsource(kg_cache)
    assert "import pickle" not in source
    assert "pickle.load" not in source


def test_corrupted_cache_returns_none(cache_dir):
    path = kg_cache.cache_path(cache_dir)
    path.write_text("{not json", encoding="utf-8")
    assert kg_cache.load_graph(path) is None


def test_missing_cache_returns_none(cache_dir):
    assert kg_cache.load_graph(kg_cache.cache_path(cache_dir)) is None
