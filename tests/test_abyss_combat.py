"""超弦空間（深淵）通用戰鬥模組與角色輪切設定的離線單元測試。"""

import json
import types
import unittest
import numpy as np

from agent.custom.action.AbyssTeamSelect import (
    DEFAULT_FALLBACK_PRESET,
    TARGET_DYNAMIC_NODE,
    detail_has_missing_character,
    detail_missing_weapon_count,
    is_team_built,
    parse_row_completeness,
    parse_team_levels,
    pick_best_recommended_row,
    resolve_captain_profile,
    row_owned_valkyrie_count,
    team_has_locked_slot,
    team_suitability_score,
    weapon_slot_has_unowned_banner,
)
from agent.custom.action.Role.CharacterCombat import CharacterCombat
from agent.custom.utils.CharacterProfiles import CHARACTER_PROFILES, MUMU_TOUCH_ACTIONS


class _FakeFuture:
    def __init__(self, value=None, succeeded=True):
        self._value = value
        self.succeeded = succeeded

    def wait(self):
        return self

    def get(self):
        return self._value


class _FakeController:
    def __init__(self):
        self.touches = []

    def post_screencap(self):
        return _FakeFuture(value=object())

    def post_touch_down(self, x, y):
        self.touches.append(("down", x, y))
        return _FakeFuture()

    def post_touch_up(self):
        self.touches.append(("up",))
        return _FakeFuture()


class _FakeTasker:
    def __init__(self):
        self.stopping = False
        self.controller = _FakeController()


class _FakeContext:
    def __init__(self, hit_nodes=None, ocr_texts=None):
        self.tasker = _FakeTasker()
        self.hit_nodes = set({"角色战斗-生命HUD"} if hit_nodes is None else hit_nodes)
        self.ocr_texts = dict(ocr_texts or {})
        self.actions = []

    def get_node_data(self, _node):
        return None

    def run_recognition(self, node, _image, pipeline_override=None):
        if node in self.ocr_texts:
            items = [types.SimpleNamespace(text=t, box=[0, 0, 10, 10]) for t in self.ocr_texts[node]]
            return types.SimpleNamespace(hit=bool(items), all_results=items)
        return types.SimpleNamespace(hit=(node in self.hit_nodes), all_results=[])

    def run_action(self, node, pipeline_override=None):
        self.actions.append((node, pipeline_override))
        return types.SimpleNamespace(success=True)


def _make_argv(character, variant, confirmed_signet="", task_id=1):
    return types.SimpleNamespace(
        custom_action_param=json.dumps({
            "character": character,
            "variant": variant,
            "confirmed_signet": confirmed_signet,
        }),
        task_detail=types.SimpleNamespace(task_id=task_id),
    )


class AbyssCombatTests(unittest.TestCase):
    def test_abyss_starter_profiles_loaded(self):
        for role, variant in (
            ("通用角色", "abyss_carry"),
            ("通用队伍", "abyss_rotate"),
            ("真我·人之律者", "abyss_czcx"),
            ("时序之律者", "abyss_bianli"),
            ("次生银翼", "abyss_world"),
            ("爱愿妖精", "abyss_cup"),
            ("窈窕谍影", "abyss_wheel"),
            ("孑遗千星", "abyss_oblivion"),
        ):
            profile = CHARACTER_PROFILES[role]["variants"][variant]
            self.assertEqual(profile.get("mode"), "abyss")
            self.assertEqual(profile.get("requires_signet"), "")
            self.assertFalse(profile.get("elysian_support"))

    def test_elysian_profile_still_requires_confirmed_signet(self):
        combat = CharacterCombat()
        ctx = _FakeContext()
        self.assertFalse(combat._run(ctx, _make_argv("真我·人之律者", "elysian_czcx", "")))
        self.assertEqual(ctx.actions, [])

    def test_abyss_rotate_runs_without_signet_and_alternates_switches(self):
        combat = CharacterCombat()
        ctx = _FakeContext()
        argv = _make_argv("通用队伍", "abyss_rotate", "")

        # 第 1 輪應切第 1 位隊友 switch_1
        self.assertTrue(combat._run(ctx, argv))
        targets_round1 = [
            ov["角色战斗-触摸"]["action"]["param"]["target"][:2]
            for _, ov in ctx.actions if ov
        ]
        self.assertIn([1208, 147], targets_round1)
        self.assertNotIn([1203, 285], targets_round1)

        # 冷卻未到期時不應連續切到第 2 位
        ctx.actions.clear()
        self.assertTrue(combat._run(ctx, argv))
        targets_round2 = [
            ov["角色战斗-触摸"]["action"]["param"]["target"][:2]
            for _, ov in ctx.actions if ov
        ]
        self.assertNotIn([1208, 147], targets_round2)
        self.assertNotIn([1203, 285], targets_round2)

        # 模擬切人間隔已到，下一輪應輪到 switch_2
        combat.switch_at[(1, "通用队伍", "abyss_rotate")] -= 20
        ctx.actions.clear()
        self.assertTrue(combat._run(ctx, argv))
        targets_round3 = [
            ov["角色战斗-触摸"]["action"]["param"]["target"][:2]
            for _, ov in ctx.actions if ov
        ]
        self.assertIn([1203, 285], targets_round3)

    def test_abyss_stops_immediately_on_revive_or_settlement_popup(self):
        combat = CharacterCombat()
        ctx = _FakeContext(hit_nodes={"角色战斗-生命HUD", "超弦空间-死人了退出任务"})
        self.assertTrue(combat._run(ctx, _make_argv("通用角色", "abyss_carry", "")))
        self.assertEqual(ctx.actions, [])
        self.assertEqual(ctx.tasker.controller.touches, [])

    def test_recommend_row_selection_top_down_and_captain_routing(self):
        # 合成圖1：第 1 隊僅第 4 格（協同者/人偶 x=500~575）有黃色「未擁有」條，三位女武神全擁有 -> 仍選第 1 隊 (3/3)
        synth_elf_missing = np.zeros((720, 1280, 3), dtype=np.uint8)
        synth_elf_missing[275:292, 500:575] = [40, 210, 240]
        self.assertEqual(row_owned_valkyrie_count(synth_elf_missing, None, 200, 315), 3)
        self.assertEqual(pick_best_recommended_row(synth_elf_missing), (3, 253, 1))

        # 合成圖：第 1 隊第 2 格女武神有黃色「未擁有」條，第 2 隊三位女武神全有 -> 應由上到下選第 2 隊
        synth = np.zeros((720, 1280, 3), dtype=np.uint8)
        synth[275:292, 320:395] = [40, 210, 240]  # BGR 黃色橫條於 Row 1 Col 2
        self.assertEqual(row_owned_valkyrie_count(synth, None, 200, 315), 2)
        self.assertEqual(row_owned_valkyrie_count(synth, None, 330, 445), 3)
        self.assertEqual(pick_best_recommended_row(synth), (3, 383, 2))

        # 驗證隊長識別對應腳本
        role, variant, _ = resolve_captain_profile("時間於沉默裡喧囂 3/3 隊長技能 時序之律者作為隊長時，啟動命運之輪")
        self.assertEqual((role, variant), ("时序之律者", "abyss_bianli"))

        role, variant, _ = resolve_captain_profile("無瑕之眷 真我·人之律者作為隊長時，啟動命運之輪")
        self.assertEqual((role, variant), ("真我·人之律者", "abyss_czcx"))

        role, variant, _ = resolve_captain_profile("客座傳奇 3/3 隊長技能 次生銀翼作為隊長時，啟動世界之星")
        self.assertEqual((role, variant), ("次生银翼", "abyss_world"))

        role, variant, _ = resolve_captain_profile("夢與幸充盈之愛 3/3 隊長技能 嗨♪愛願妖精♥作為隊長時，啟動天衍之杯")
        self.assertEqual((role, variant), ("爱愿妖精", "abyss_cup"))

        role, variant, _ = resolve_captain_profile("洛絲薇瑟的身分 3/3 隊長技能 窈窕諜影作為隊長時，啟動命運之輪")
        self.assertEqual((role, variant), ("窈窕谍影", "abyss_wheel"))

        role, variant, _ = resolve_captain_profile("致友人們 3/3 隊長技能 孑遺千星作為隊長時，啟動無存之儀")
        self.assertEqual((role, variant), ("孑遗千星", "abyss_oblivion"))

        # 繁中 OCR 實測常把「孑」誤識為「子」
        role, variant, _ = resolve_captain_profile("致友人們 3/3 隊長技能 子遺千星作為隊長時，啟動無存之儀")
        self.assertEqual((role, variant), ("孑遗千星", "abyss_oblivion"))

        role, variant, _ = resolve_captain_profile("未知隊長作為隊長時，啟動命運之輪 3/3")
        self.assertEqual((role, variant), ("通用队伍", "abyss_rotate"))

        # 第一部流血隊（如蘇莎娜）無專屬配置時也應走三人輪切，確保輔助能切上來掛流血/脆弱
        role, variant, _ = resolve_captain_profile("永不熄滅的熱情 全隊角色物理傷害提高22.0%；全隊對流血狀態下的敵人造成的全傷害提高24.0%")
        self.assertEqual((role, variant), ("通用队伍", "abyss_rotate"))
        self.assertTrue(TARGET_DYNAMIC_NODE)

    def test_level_parsing_and_built_team_scoring(self):
        ocr_items = [
            {"box": [430, 430, 70, 21], "text": "LV.80"},
            {"box": [78, 430, 57, 23], "text": "LV.1"},
            {"box": [250, 430, 70, 21], "text": "LV.80"},
            {"box": [71, 515, 188, 27], "text": "永不凋零的誓約"},
        ]
        levels = parse_team_levels(ocr_items)
        self.assertEqual(levels, [1, 80, 80])
        self.assertFalse(is_team_built(levels))
        self.assertTrue(is_team_built([80, 80, 80]))

        # 全員滿等的第 2 隊應優先於含 LV.1 隊長的官方第 1 隊
        unbuilt_rank1 = team_suitability_score(3, [1, 80, 80], False, rank_idx=0)
        built_rank2 = team_suitability_score(3, [80, 80, 80], True, rank_idx=1)
        self.assertGreater(built_rank2, unbuilt_rank1)

    def test_weapon_completeness_detection_and_fallback_preset(self):
        # 1) 解析陣容完整度百分比
        comp_ocr = [
            {"box": [830, 270, 55, 22], "text": "95%"},
            {"box": [830, 400, 65, 22], "text": "100%"},
            {"box": [830, 530, 55, 22], "text": "80%"},
        ]
        self.assertEqual(parse_row_completeness(comp_ocr, 200, 315), 95)
        self.assertEqual(parse_row_completeness(comp_ocr, 330, 445), 100)
        self.assertEqual(parse_row_completeness(comp_ocr, 460, 575), 80)

        # 2) 「陣容查看」彈窗內第 3 位武器格出現 #FFDF4D (BGR: 77, 223, 255) 未擁有橫條 -> 偵測缺 1 把武器
        detail_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        detail_img[468:486, 545:638] = [77, 223, 255]
        self.assertFalse(weapon_slot_has_unowned_banner(detail_img, 140, 250))
        self.assertFalse(weapon_slot_has_unowned_banner(detail_img, 285, 395))
        self.assertTrue(weapon_slot_has_unowned_banner(detail_img, 430, 540))
        self.assertEqual(detail_missing_weapon_count(detail_img, []), 1)

        # 3) 純 OCR 亦能命中「未擁有」武器與角色
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertEqual(
            detail_missing_weapon_count(blank, [{"box": [560, 320, 60, 20], "text": "未擁有"}]),
            1,
        )
        self.assertTrue(detail_has_missing_character([{"box": [200, 200, 60, 20], "text": "未擁有"}]))
        self.assertFalse(detail_has_missing_character([{"box": [200, 200, 60, 20], "text": "死生之律者"}]))

        # 4) 所有推薦陣容皆缺武器或角色時，應回退至預設編隊（預設 K隊：時序之律者）並綁定時序腳本
        from agent.custom.action.AbyssTeamSelect import AbyssTeamSelect

        selector = AbyssTeamSelect()
        overrides = []
        selected_presets = []
        selector._open_dialog = lambda _ctx, _ctrl: blank
        selector._scan_candidates = lambda _ctx, _ctrl, _img, require_full_weapons=True: []
        selector._select_fallback_preset = lambda _ctx, _ctrl, preset=DEFAULT_FALLBACK_PRESET: (
            selected_presets.append(preset) or True
        )
        selector._inspect_applied_team = lambda _ctx, _ctrl: (
            [80, 80, 80],
            "时序之律者",
            "abyss_bianli",
            "精确匹配队长 时序之律者",
        )
        ctx = _FakeContext()
        ctx.override_pipeline = lambda ov: overrides.append(ov)
        self.assertTrue(selector._run(ctx, {}))
        self.assertEqual(selected_presets, [DEFAULT_FALLBACK_PRESET])
        self.assertEqual(len(overrides), 1)
        param = overrides[0][TARGET_DYNAMIC_NODE]["action"]["param"]["custom_action_param"]
        self.assertEqual(param["character"], "时序之律者")
        self.assertEqual(param["variant"], "abyss_bianli")

    def test_star_ring_ocr_gate_and_burst_phase_combo(self):
        combat = CharacterCombat()
        key = (7, "时序之律者", "abyss_bianli")
        argv = _make_argv("时序之律者", "abyss_bianli", "", task_id=7)

        # 1) 開場有 initial_switch_delay_s(6s) 且星之环未满 (50/140)：不空切、不点星环、不进入爆发阶段
        ctx = _FakeContext(ocr_texts={"深渊-通用OCR": ["50/140"]})
        self.assertTrue(combat._run(ctx, argv))
        taps = [ov["角色战斗-触摸"]["action"]["param"]["target"][:2] for _, ov in ctx.actions if ov]
        self.assertNotIn([1208, 147], taps)
        self.assertNotIn(MUMU_TOUCH_ACTIONS["star_ring"], taps)
        self.assertNotIn(key, combat.burst_until)

        # 2) 模拟星环已满 (140/140)：触发星环并进入 25s 爆发阶段，即使大招就绪也不能同轮抢放断环
        combat.star_ring_at[key] -= 20
        combat.ultimate_at[key] -= 30
        ctx.actions.clear()
        ctx.tasker.controller.touches.clear()
        ctx.ocr_texts["深渊-通用OCR"] = ["140/140"]
        self.assertTrue(combat._run(ctx, argv))
        taps = [ov["角色战斗-触摸"]["action"]["param"]["target"][:2] for _, ov in ctx.actions if ov]
        self.assertIn(MUMU_TOUCH_ACTIONS["star_ring"], taps)
        self.assertNotIn(MUMU_TOUCH_ACTIONS["ultimate"], taps)
        self.assertGreater(combat.burst_until[key], combat.burst_started_at[key])

        # 3) 爆发期下轮：执行 burst_cycle（包含 branch 长按普攻 -> 紧接 weapon 寻木），在 burst_ult_delay_s 到期前不放必杀技
        combat.ultimate_at[key] -= 30
        combat.switch_at[key] -= 6  # > burst_switch_interval_s(4.5), < switch_interval_s(14) -> 爆发期高频召唤影侍
        ctx.actions.clear()
        ctx.tasker.controller.touches.clear()
        self.assertTrue(combat._run(ctx, argv))
        taps = [ov["角色战斗-触摸"]["action"]["param"]["target"][:2] for _, ov in ctx.actions if ov]
        self.assertIn([1208, 147], taps)  # 影侍1助战
        self.assertNotIn(MUMU_TOUCH_ACTIONS["ultimate"], taps)  # 未满 burst_ult_delay_s(18s) 不放大招
        self.assertIn(("down", *MUMU_TOUCH_ACTIONS["attack"]), ctx.tasker.controller.touches)  # branch 长按攻击

        # 4) 爆发末段（>= 18s）：放行大招收尾
        combat.burst_started_at[key] -= 19
        combat.ultimate_at[key] -= 30
        ctx.actions.clear()
        self.assertTrue(combat._run(ctx, argv))
        taps = [ov["角色战斗-触摸"]["action"]["param"]["target"][:2] for _, ov in ctx.actions if ov]
        self.assertIn(MUMU_TOUCH_ACTIONS["ultimate"], taps)

    def test_cycles_per_run_and_throttled_hud_checks(self):
        combat = CharacterCombat()
        ctx = _FakeContext(ocr_texts={"深渊-通用OCR": ["50/140"]})
        argv = types.SimpleNamespace(
            custom_action_param=json.dumps({
                "character": "时序之律者",
                "variant": "abyss_bianli",
                "confirmed_signet": "",
                "cycles_per_run": 2,
            }),
            task_detail=types.SimpleNamespace(task_id=9),
        )
        # 2 輪 cycle 只在每輪開頭各檢查一次 HUD，而非每個按鍵都截圖
        orig_screencap = ctx.tasker.controller.post_screencap
        screencap_count = 0
        def counted_screencap():
            nonlocal screencap_count
            screencap_count += 1
            return orig_screencap()
        ctx.tasker.controller.post_screencap = counted_screencap
        self.assertTrue(combat._run(ctx, argv))
        self.assertLessEqual(screencap_count, 3)
        self.assertGreaterEqual(len(ctx.actions), 12)

    def test_hold_ultimate_for_love_elf(self):
        combat = CharacterCombat()
        argv = _make_argv("爱愿妖精", "abyss_cup", "", task_id=8)
        ctx = _FakeContext(ocr_texts={"深渊-通用OCR": ["80/175"]})
        self.assertTrue(combat._run(ctx, argv))
        self.assertIn(("down", *MUMU_TOUCH_ACTIONS["ultimate"]), ctx.tasker.controller.touches)
        self.assertIn(("up",), ctx.tasker.controller.touches)

    def test_abyss_hud_miss_grace_preserves_burst_and_switch_index(self):
        combat = CharacterCombat()
        key = (11, "时序之律者", "abyss_bianli")
        argv = _make_argv("时序之律者", "abyss_bianli", "", task_id=11)
        combat.burst_until[key] = 999999999.0
        combat.switch_index[key] = 1
        # 大招过场动画短暂隐藏血条（无结束弹窗）：宽限期内不退场、不清空爆发与轮切索引
        ctx = _FakeContext(hit_nodes=set(), ocr_texts={"深渊-通用OCR": ["50/140"]})
        self.assertTrue(combat._run(ctx, argv))
        self.assertGreater(len(ctx.actions), 0)
        self.assertIn(key, combat.burst_until)
        self.assertEqual(combat.switch_index[key], 1)
        # 超过宽限期仍无 HUD：判定结束并清理状态
        combat.hud_missing_since[key] -= 10.0
        ctx.actions.clear()
        self.assertTrue(combat._run(ctx, argv))
        self.assertEqual(ctx.actions, [])
        self.assertNotIn(key, combat.burst_until)
        self.assertNotIn(key, combat.switch_index)

    def test_arena_custom_stop_nodes_and_dynamic_target_node(self):
        combat = CharacterCombat()
        ctx = _FakeContext(hit_nodes={"角色战斗-生命HUD", "记忆战场-出击模式-战斗结束-胜利"})
        argv = types.SimpleNamespace(
            custom_action_param=json.dumps({
                "character": "窈窕谍影",
                "variant": "abyss_wheel",
                "confirmed_signet": "",
                "stop_nodes": [
                    "记忆战场-出击模式-死人了退出任务",
                    "记忆战场-出击模式-战斗结束-胜利",
                    "记忆战场-出击模式-战斗结束-失败",
                ],
            }),
            task_detail=types.SimpleNamespace(task_id=21),
        )
        self.assertTrue(combat._run(ctx, argv))
        self.assertEqual(ctx.actions, [])

        from agent.custom.action.AbyssTeamSelect import AbyssTeamSelect

        params = AbyssTeamSelect._parse_params(types.SimpleNamespace(
            custom_action_param=json.dumps({
                "target_node": "记忆战场战斗-推荐队伍动态",
                "stop_nodes": ["记忆战场-出击模式-战斗结束-胜利"],
            })
        ))
        self.assertEqual(params["target_node"], "记忆战场战斗-推荐队伍动态")
        self.assertEqual(params["stop_nodes"], ["记忆战场-出击模式-战斗结束-胜利"])

    def test_arena_pipeline_fixes_and_three_boss_routing(self):
        from pathlib import Path
        import jsonc

        root = Path(__file__).resolve().parents[1]
        sortie = jsonc.loads((root / "assets/resource/base/pipeline/周常/记忆战场_出击.json").read_text(encoding="utf-8"))
        combat_cfg = jsonc.loads((root / "assets/resource/base/pipeline/周常/记忆战场-战斗逻辑/记忆战场角色战斗配置.json").read_text(encoding="utf-8"))
        tw_compat = jsonc.loads((root / "assets/resource/resource_tw/pipeline/繁中兼容.json").read_text(encoding="utf-8"))
        task_cfg = jsonc.loads((root / "assets/tasks/周常/记忆战场.json").read_text(encoding="utf-8"))

        # 1) 開戰與鎖定確認延遲與 next 順序，避免彈窗淡入前重複點開戰把彈窗關掉
        enter_node = sortie["记忆战场-出击模式-点击正式进入战斗"]
        self.assertGreaterEqual(enter_node["post_delay"], 1200)
        self.assertLess(
            enter_node["next"].index("记忆战场-出击模式-已进入战斗"),
            enter_node["next"].index("记忆战场-出击模式-点击正式进入战斗"),
        )
        self.assertGreaterEqual(sortie["记忆战场-出击模式-装备锁定提示-确认"]["post_delay"], 1500)
        self.assertGreaterEqual(tw_compat["记忆战场-出击模式-点击正式进入战斗"]["post_delay"], 1200)
        self.assertGreaterEqual(tw_compat["记忆战场-出击模式-装备锁定提示-确认"]["post_delay"], 1500)

        # 2) SS 首領沒有「增益模式」，切換編隊改認「預設隊伍」
        team_switch = sortie["记忆战场-出击模式-切换编队流程"]["recognition"]["param"]
        self.assertIn("预设队伍", team_switch["expected"])
        self.assertIn("預設隊伍", team_switch["expected"])

        # 3) 所有記憶戰場戰鬥模組超時放寬至 >= 15000ms，避免大招動畫誤判超時
        for node_name, node in combat_cfg.items():
            self.assertGreaterEqual(node["timeout"], 15000, node_name)

        # 4) 三隻首領依序出擊路由與任務選項
        for boss_node in ("记忆战场-讨伐模式-第一只怪", "记忆战场-讨伐模式-第二只怪", "记忆战场-讨伐模式-第三只怪"):
            self.assertEqual(sortie[boss_node]["max_hit"], 1)
        hub_next = sortie["记忆战场-出击模式-返回战场主页"]["next"]
        self.assertIn("记忆战场-讨伐模式-第二只怪", hub_next)
        self.assertIn("记忆战场-讨伐模式-第三只怪", hub_next)
        self.assertIn("记忆战场-出击目标", task_cfg["option"])

    def test_team_has_locked_slot_and_arena_lock_fallbacks(self):
        from agent.custom.action.AbyssTeamSelect import AbyssTeamSelect

        self.assertTrue(team_has_locked_slot([{"text": "角色、裝備鎖定"}]))
        self.assertTrue(team_has_locked_slot([{"text": "裝備鎖定"}]))
        self.assertTrue(team_has_locked_slot([{"text": "已锁定"}]))
        self.assertFalse(team_has_locked_slot([{"text": "LV.80"}, {"text": "預設隊伍"}]))

        blank = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1) 推薦陣容第 1 隊已鎖定時應跳過，改採第 2 隊未鎖定陣容
        selector1 = AbyssTeamSelect()
        applied1 = []
        lock_states1 = iter([True, False])
        selector1._open_dialog = lambda _ctx, _ctrl: blank
        selector1._scan_candidates = lambda _ctx, _ctrl, _img, require_full_weapons=True: [
            (3, 100, 0, 1, 253, 0),
            (3, 95, 0, 2, 383, 1),
        ]
        selector1._apply_candidate_row = lambda _ctx, _ctrl, p, y, cur: (applied1.append((p, y)) or True)
        selector1._inspect_applied_team = lambda _ctx, _ctrl: (
            ([80, 80, 80], "窈窕谍影", "abyss_wheel", "ok")
            if len(applied1) >= 2
            else ([80, 80, 80], "时序之律者", "abyss_bianli", "locked")
        )
        selector1._is_current_team_locked = lambda _ctx, _ctrl, image=None: next(lock_states1)
        overrides1 = []
        ctx1 = _FakeContext()
        ctx1.override_pipeline = lambda ov: overrides1.append(ov)
        self.assertTrue(selector1._run(ctx1, {"target_node": "记忆战场战斗-推荐队伍动态"}))
        self.assertEqual(applied1, [(0, 253), (0, 383)])
        self.assertEqual(
            overrides1[0]["记忆战场战斗-推荐队伍动态"]["action"]["param"]["custom_action_param"]["character"],
            "窈窕谍影",
        )

        # 2) 預設 K隊 已鎖定時，應切換至 _select_unlocked_preset 找到的未鎖定預設編隊
        selector2 = AbyssTeamSelect()
        selector2._open_dialog = lambda _ctx, _ctrl: blank
        selector2._scan_candidates = lambda _ctx, _ctrl, _img, require_full_weapons=True: []
        selector2._select_fallback_preset = lambda _ctx, _ctrl, preset=DEFAULT_FALLBACK_PRESET: True
        selector2._inspect_applied_team = lambda _ctx, _ctrl: ([80, 80, 80], "时序之律者", "abyss_bianli", "k")
        lock_states2 = iter([True, False])
        selector2._is_current_team_locked = lambda _ctx, _ctrl, image=None: next(lock_states2)
        selector2._select_unlocked_preset = lambda _ctx, _ctrl, tried, min_lv: (
            [80, 80, 80], "次生银翼", "abyss_world", "preset2"
        )
        overrides2 = []
        ctx2 = _FakeContext()
        ctx2.override_pipeline = lambda ov: overrides2.append(ov)
        self.assertTrue(selector2._run(ctx2, {"target_node": "记忆战场战斗-推荐队伍动态"}))
        self.assertEqual(
            overrides2[0]["记忆战场战斗-推荐队伍动态"]["action"]["param"]["custom_action_param"]["character"],
            "次生银翼",
        )

        # 3) 無未鎖定預設編隊時，放寬武器完整度重掃推薦陣容；若仍全鎖定則回傳 False 停止死循環
        selector3 = AbyssTeamSelect()
        scan_flags3 = []
        selector3._open_dialog = lambda _ctx, _ctrl: blank
        def fake_scan(_ctx, _ctrl, _img, require_full_weapons=True):
            scan_flags3.append(require_full_weapons)
            return [] if require_full_weapons else [(3, 80, 0, 1, 253, 0)]
        selector3._scan_candidates = fake_scan
        selector3._apply_candidate_row = lambda _ctx, _ctrl, p, y, cur: True
        selector3._select_fallback_preset = lambda _ctx, _ctrl, preset=DEFAULT_FALLBACK_PRESET: True
        selector3._select_unlocked_preset = lambda _ctx, _ctrl, tried, min_lv: None
        selector3._inspect_applied_team = lambda _ctx, _ctrl: ([80, 80, 80], "真我·人之律者", "abyss_czcx", "rel")
        lock_states3 = iter([True, False, False])
        selector3._is_current_team_locked = lambda _ctx, _ctrl, image=None: next(lock_states3)
        overrides3 = []
        ctx3 = _FakeContext()
        ctx3.override_pipeline = lambda ov: overrides3.append(ov)
        self.assertTrue(selector3._run(ctx3, {"target_node": "记忆战场战斗-推荐队伍动态"}))
        self.assertEqual(scan_flags3, [True, False])
        self.assertEqual(
            overrides3[0]["记忆战场战斗-推荐队伍动态"]["action"]["param"]["custom_action_param"]["character"],
            "真我·人之律者",
        )

        # 4) 所有候選與預設都鎖定時應回傳 False 避免死循環
        selector4 = AbyssTeamSelect()
        selector4._open_dialog = lambda _ctx, _ctrl: blank
        selector4._scan_candidates = lambda _ctx, _ctrl, _img, require_full_weapons=True: []
        selector4._select_fallback_preset = lambda _ctx, _ctrl, preset=DEFAULT_FALLBACK_PRESET: True
        selector4._select_unlocked_preset = lambda _ctx, _ctrl, tried, min_lv: None
        selector4._inspect_applied_team = lambda _ctx, _ctrl: ([80, 80, 80], "时序之律者", "abyss_bianli", "k")
        selector4._is_current_team_locked = lambda _ctx, _ctrl, image=None: True
        ctx4 = _FakeContext()
        ctx4.override_pipeline = lambda _ov: None
        self.assertFalse(selector4._run(ctx4, {"target_node": "记忆战场战斗-推荐队伍动态"}))

    def test_scan_candidates_rejects_low_completeness_and_missing_stigmata(self):
        from agent.custom.action.AbyssTeamSelect import (
            DETAIL_EQUIP_OCR_ROI,
            MIN_COMPLETENESS,
            AbyssTeamSelect,
        )

        self.assertEqual(MIN_COMPLETENESS, 90)
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1) 完整度 70%（< 90%）即使 3/3 角色擁有也應直接被 _scan_candidates 拒收
        selector = AbyssTeamSelect()
        ctrl = _FakeController()
        ctrl.post_screencap = lambda: _FakeFuture(value=blank)
        ctrl.post_swipe = lambda *args, **kwargs: _FakeFuture()

        def fake_ocr(_ctx, _img, roi):
            if roi == [600, 190, 320, 410]:
                return [
                    {"box": [850, 265, 50, 26], "text": "70%"},
                    {"box": [850, 395, 50, 26], "text": "95%"},
                    {"box": [850, 525, 50, 26], "text": "40%"},
                ]
            return []

        selector._ocr = fake_ocr
        detail_calls = []
        selector._check_row_weapons_complete = lambda _c, _ctrl, apply_y: (detail_calls.append(apply_y) or (True, 0))
        candidates = selector._scan_candidates(_FakeContext(), ctrl, blank, require_full_weapons=True)
        # 僅 row 2 (95%) 應進候選，row 1 (70%) 與 row 3 (40%) 應直接拒收且不觸發 detail 檢查
        self.assertEqual([(c[2], c[3]) for c in candidates], [(0, 2), (1, 2)])
        self.assertEqual(detail_calls, [383, 383])

        # 2) 「陣容查看」中聖痕欄 (x=700, 在 DETAIL_EQUIP_OCR_ROI 內) 出現「未擁有」時應回傳 False
        selector2 = AbyssTeamSelect()
        selector2._click = lambda *args, **kwargs: None
        selector2._detail_dialog_open = lambda _c, _img: True

        def fake_ocr_stigmata(_ctx, _img, roi):
            if roi == DETAIL_EQUIP_OCR_ROI:
                return [{"box": [700, 200, 52, 21], "text": "未擁有"}]
            return []

        selector2._ocr = fake_ocr_stigmata
        ok_stig, _ = selector2._check_row_weapons_complete(_FakeContext(), ctrl, 383)
        self.assertFalse(ok_stig)

        # 3) 武器、角色與聖痕皆齊全時應回傳 True
        selector2._ocr = lambda _ctx, _img, roi: []
        ok_full, missing_w = selector2._check_row_weapons_complete(_FakeContext(), ctrl, 383)
        self.assertTrue(ok_full)
        self.assertEqual(missing_w, 0)


if __name__ == "__main__":
    unittest.main()
