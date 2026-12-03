# Copyright (C) 2026 aba666aba
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# 本文件是中医药智能问答系统 (TCMAI) 的一部分，按 AGPL-3.0-or-later 分发。

"""核心规则的离线契约测试。

这些用例**不加载任何模型权重**，因此可以在 CI 上稳定运行，
覆盖的是"出错代价最高、且完全由规则决定"的四块：

1. PII 脱敏（手机号 / 邮箱必须离开查询链路，中医药词条必须保留）；
2. 结果校验（绝对化断言过滤、免责声明、典籍溯源）；
3. 配伍禁忌表的数据契约（十八反 / 十九畏 的形态与关键条目）；
4. 症状分析与养生建议的返回契约。

背景：TCMAI 有 2.5 万行代码，原先只有 4 个测试文件、22 个用例，
且其中 4 个必须先下载 ~1GB 权重才会执行——核心规则在 CI 上是空白的。
"""

import pytest

from core.data_desensitize import desensitize_query, desensitize_query_text
from core.result_verify import ResultVerifier
from core.symptom_analysis import SymptomAnalyzer
from core.tcm_config import INCOMPATIBLE_HERBS, generate_health_tips

PHONE = "138" + "1234" + "5678"          # 拼接构造，避免整串号码触发凭据扫描
EMAIL = "abc" + "@" + "example.com"


# ---------------------------------------------------------------- PII 脱敏

def test_desensitize_query_masks_phone_and_email():
    out = desensitize_query(f"我失眠乏力，电话{PHONE}，邮箱{EMAIL}")
    assert PHONE not in out, "手机号未被脱敏"
    assert EMAIL not in out, "邮箱未被脱敏"
    assert "****" in out, "脱敏后应保留局部掩码，便于用户核对"


def test_desensitize_query_keeps_tcm_terms():
    """当归/黄芪这类中医药词不能被姓名规则误伤，否则检索与推理都会退化。"""
    out = desensitize_query("失眠，开点当归和黄芪")
    assert "当归" in out
    assert "黄芪" in out


def test_desensitize_query_text_removes_identifiers_entirely():
    out = desensitize_query_text(f"电话{PHONE}，邮箱{EMAIL}，症状是失眠")
    assert PHONE not in out
    assert EMAIL not in out
    assert "已移除" in out
    assert "失眠" in out


# ---------------------------------------------------------------- 结果校验

@pytest.fixture(scope="module")
def verifier():
    return ResultVerifier()


def test_verifier_replaces_absolute_claims(verifier):
    result = verifier.verify("本方保证治愈失眠，绝无副作用。", {"herbs": [{"name": "当归"}]})
    assert "保证治愈" not in result["answer"], "绝对化断言未被替换"
    assert "绝对化断言" in result["answer"], "替换后应留下可追溯的说明"


def test_verifier_always_returns_disclaimer(verifier):
    result = verifier.verify("普通回答", {})
    assert result["disclaimer"].strip(), "免责声明不能为空"
    assert "参考" in result["disclaimer"] or "医师" in result["disclaimer"]


def test_verifier_adds_classic_source(verifier):
    # 注意：_add_source() 在 knowledge 为空时直接返回原文（见 result_verify.py:108-110），
    # 所以溯源用例必须带一条检索结果，否则测的不是溯源逻辑。
    result = verifier.verify("参见《本草纲目》的记载。", {"herbs": [{"name": "当归"}]})
    assert "【典籍来源】" in result["answer"]
    assert "本草纲目" in result["answer"]


def test_verifier_keeps_plain_answer_untouched(verifier):
    plain = "建议规律作息，必要时就诊。"
    result = verifier.verify(plain, {})
    assert result["answer"].startswith(plain)


# ---------------------------------------------------------------- 配伍禁忌

def test_incompatible_table_shape():
    assert {"十八反", "十九畏", "孕妇禁用"} <= set(INCOMPATIBLE_HERBS)
    for category in ("十八反", "十九畏"):
        pairs = INCOMPATIBLE_HERBS[category]
        assert pairs, f"{category} 不能为空"
        for pair in pairs:
            assert isinstance(pair, tuple) and len(pair) == 2, f"{category} 条目应为二元组: {pair!r}"
            a, b = pair
            assert a and b and a != b, f"{category} 条目非法: {pair!r}"


def test_incompatible_table_keeps_known_pairs():
    """钉住几条教材级条目，防止数据被误删（删了不会报错，只会静默失效）。"""
    assert ("甘草", "甘遂") in INCOMPATIBLE_HERBS["十八反"]
    assert ("人参", "五灵脂") in INCOMPATIBLE_HERBS["十九畏"]


def test_pregnancy_forbidden_list_is_strings():
    items = INCOMPATIBLE_HERBS["孕妇禁用"]
    assert items
    assert all(isinstance(name, str) and name for name in items)


# ---------------------------------------------------------------- 症状分析

def test_symptom_analyzer_empty_input_returns_empty_result():
    result = SymptomAnalyzer().analyze([])
    for key in ("standardized", "syndromes", "contraindications", "suggestions"):
        assert result[key] == []


def test_symptom_analyzer_maps_known_symptoms():
    result = SymptomAnalyzer().analyze(["失眠", "乏力"])
    assert result["standardized"], "已知症状应被标准化"
    names = [getattr(s, "name", s) for s in result["standardized"]]
    assert "失眠" in names


def test_health_tips_are_deterministic_for_same_input():
    first = generate_health_tips({"失眠", "乏力"})
    second = generate_health_tips({"失眠", "乏力"})
    assert first == second
    assert all(isinstance(tip, str) and tip for tip in first)
