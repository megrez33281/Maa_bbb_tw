"""超弦空间官方推荐阵容选择与队长脚本自动匹配。"""

from __future__ import annotations

import json
import re
import time
import numpy as np
from maa.custom_action import CustomAction

from ..utils.CharacterProfiles import CHARACTER_PROFILES
from ..utils.ElysianPolicy import compare_key, normalize
from ..utils.ZhConv import to_simplified

# 推荐阵容弹窗（1280×720 逻辑坐标）：前三列为女武神，第四列为协同者/人偶。
VALKYRIE_COLS = ((220, 305), (315, 400), (405, 490))
RECOMMEND_ROWS = (
    (1, (200, 315), 253),
    (2, (330, 445), 383),
    (3, (460, 575), 513),
)
APPLY_BTN_X = 1010
RECOMMEND_ENTRY_POINT = (790, 230)
RECOMMEND_CLOSE_POINT = (1110, 80)
COMPLETENESS_TOGGLE_ROI = [1010, 125, 140, 60]
COMPLETENESS_TOGGLE_POINT = (1075, 155)
ROW_COMPLETENESS_ROI = [600, 190, 320, 410]
DETAIL_TRIGGER_X = 262
DETAIL_CLOSE_POINT = (1169, 79)
DETAIL_CHECK_ROI = [450, 40, 400, 80]
DETAIL_DIALOG_MARKERS = ("阵容查看",)
DETAIL_WEAPON_X = (545, 640)
DETAIL_WEAPON_ROWS = (
    (140, 250),
    (285, 395),
    (430, 540),
)
DETAIL_WEAPON_OCR_ROI = [535, 130, 115, 420]
DETAIL_EQUIP_OCR_ROI = [535, 130, 580, 420]
DETAIL_CHAR_OCR_ROI = [80, 130, 455, 420]
MIN_COMPLETENESS = 90
PRESET_ENTRY_POINT = (486, 116)
PRESET_CHECK_ROI = [900, 0, 380, 720]
PRESET_LIST_ROI = [120, 50, 1040, 580]
PRESET_USE_POINT = (1160, 680)
PRESET_BACK_POINT = (120, 40)
PRESET_CARD_REGIONS = (
    ((120, 55, 510, 225), (360, 185)),
    ((630, 55, 510, 225), (860, 185)),
    ((120, 285, 510, 225), (360, 415)),
    ((630, 285, 510, 225), (860, 415)),
)
TEAM_LOCK_OCR_ROI = [35, 220, 540, 140]
DEFAULT_FALLBACK_PRESET = "K隊"
CAPTAIN_SKILL_ROI = [30, 430, 620, 190]
DIALOG_CHECK_ROI = [200, 20, 960, 240]
DIALOG_MARKERS = ("推荐阵容", "官方推荐", "完整度优先", "阵容完整度")
TARGET_DYNAMIC_NODE = "超限空间战斗-推荐队伍动态"
MIN_BUILT_LEVEL = 70
MAX_TEAM_TRIALS = 6
GENERIC_ROLES = ("通用角色", "通用队伍")


def parse_team_levels(ocr_items) -> list[int]:
    """從編隊介面 CAPTAIN_SKILL_ROI 的 OCR 結果由左至右解析出戰女武神等級。"""
    hits = []
    for item in ocr_items or ():
        text = str(item.get("text", "") or "")
        m = re.search(r"LV\s*\.?\s*(\d+)", text, re.IGNORECASE)
        if not m:
            continue
        box = item.get("box", (0, 0, 0, 0))
        cx = box[0] + box[2] / 2.0
        hits.append((cx, int(m.group(1))))
    hits.sort(key=lambda pair: pair[0])
    return [lv for _, lv in hits[:3]]


def is_team_built(levels: list[int], min_level: int = MIN_BUILT_LEVEL) -> bool:
    """檢查隊伍是否已練滿（無低等未練角色；若未辨識到等級則不誤判淘汰）。"""
    if not levels:
        return True
    return all(lv >= min_level for lv in levels)


def team_has_locked_slot(ocr_items) -> bool:
    """檢查編隊角色區 OCR 是否包含記憶戰場「鎖定」提示（如「角色、裝備鎖定」）。"""
    for item in ocr_items or ():
        text = to_simplified(str(item.get("text", "") or ""))
        if "锁定" in text:
            return True
    return False


def team_suitability_score(
    owned: int,
    levels: list[int],
    has_dedicated_profile: bool,
    rank_idx: int,
    min_level: int = MIN_BUILT_LEVEL,
) -> tuple[int, int, int, int, int, int]:
    """為候選推薦陣容評分：優先全員練度達標 > 隊長練度達標 > 擁有數 > 達標人數 > 專屬腳本 > 推薦順位。"""
    all_built = 1 if is_team_built(levels, min_level) else 0
    captain_built = 1 if (not levels or levels[0] >= min_level) else 0
    built_count = sum(1 for lv in levels if lv >= min_level) if levels else owned
    return (
        all_built,
        captain_built,
        owned,
        built_count,
        1 if has_dedicated_profile else 0,
        -rank_idx,
    )


def slot_has_unowned_banner(frame_bgr: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> bool:
    """检查单个女武神头像底部是否存在连续横向黄色「未拥有」条带（忽略四边泛光）。"""
    strip = frame_bgr[y0 + 60:y1, x0:x1]
    if strip.size == 0:
        return False
    b = strip[:, :, 0].astype(np.int16)
    g = strip[:, :, 1].astype(np.int16)
    r = strip[:, :, 2].astype(np.int16)
    yellow = (r > 200) & (g > 170) & (b < 110)
    max_row_width = int(yellow.sum(axis=1).max()) if yellow.size else 0
    return max_row_width >= 48


def _ocr_unowned_cols(ocr_items, y0: int, y1: int) -> set[int]:
    """从 OCR 文本中补充定位落在前 3 位女武神列内的「未拥有」标记。"""
    cols = set()
    for item in ocr_items or ():
        if "未拥有" not in to_simplified(item.get("text", "")):
            continue
        x, y, w, h = item.get("box", (0, 0, 0, 0))
        cx = x + w / 2.0
        cy = y + h / 2.0
        if not (y0 <= cy <= y1):
            continue
        for idx, (c0, c1) in enumerate(VALKYRIE_COLS):
            if c0 - 10 <= cx <= c1 + 10:
                cols.add(idx)
    return cols


def row_owned_valkyrie_count(frame_bgr: np.ndarray, ocr_items, y0: int, y1: int) -> int:
    """统计该推荐行前 3 位女武神（忽略第 4 位人偶/协同者）中已拥有的数量。"""
    unowned = _ocr_unowned_cols(ocr_items, y0, y1)
    for idx, (x0, x1) in enumerate(VALKYRIE_COLS):
        if idx not in unowned and slot_has_unowned_banner(frame_bgr, x0, x1, y0, y1):
            unowned.add(idx)
    return 3 - len(unowned)


def parse_row_completeness(ocr_items, y0: int, y1: int) -> int | None:
    """解析該推薦列的「陣容完整度 XX%」，找不到則回傳 None。"""
    for item in ocr_items or ():
        box = item.get("box", (0, 0, 0, 0))
        cy = box[1] + box[3] / 2.0
        if not (y0 <= cy <= y1):
            continue
        m = re.search(r"(\d{1,3})\s*%", str(item.get("text", "") or ""))
        if m:
            val = int(m.group(1))
            if 0 <= val <= 100:
                return val
    return None


def weapon_slot_has_unowned_banner(frame_bgr: np.ndarray, y0: int, y1: int) -> bool:
    """檢查「陣容查看」彈窗內單一武器格中央是否有亮黃色「未擁有」橫條（#FFDF4D）。"""
    x0, x1 = DETAIL_WEAPON_X
    mid = frame_bgr[y0 + 25:y0 + 70, x0:x1]
    if mid.size == 0:
        return False
    b = mid[:, :, 0].astype(np.int16)
    g = mid[:, :, 1].astype(np.int16)
    r = mid[:, :, 2].astype(np.int16)
    banner = (r >= 245) & (g >= 215) & (b <= 88)
    row_widths = banner.sum(axis=1)
    return int((row_widths >= 45).sum()) >= 6


def detail_missing_weapon_count(frame_bgr: np.ndarray, ocr_items=None) -> int:
    """統計「陣容查看」彈窗內前 3 位女武神的武器格中標記「未擁有」的數量。"""
    missing_rows = set()
    for item in ocr_items or ():
        if "未拥有" not in to_simplified(item.get("text", "")):
            continue
        x, y, w, h = item.get("box", (0, 0, 0, 0))
        cx = x + w / 2.0
        cy = y + h / 2.0
        if not (DETAIL_WEAPON_X[0] - 20 <= cx <= DETAIL_WEAPON_X[1] + 20):
            continue
        for idx, (y0, y1) in enumerate(DETAIL_WEAPON_ROWS):
            if y0 <= cy <= y1:
                missing_rows.add(idx)
    for idx, (y0, y1) in enumerate(DETAIL_WEAPON_ROWS):
        if idx not in missing_rows and weapon_slot_has_unowned_banner(frame_bgr, y0, y1):
            missing_rows.add(idx)
    return len(missing_rows)


def detail_has_missing_character(ocr_items=None) -> bool:
    """檢查「陣容查看」彈窗左側角色區是否出現「未擁有」文字。"""
    for item in ocr_items or ():
        if "未拥有" in to_simplified(item.get("text", "")):
            return True
    return False


def detail_has_missing_equipment(ocr_items=None) -> bool:
    """檢查「陣容查看」彈窗武器與聖痕區是否出現任何「未擁有」文字。"""
    return detail_has_missing_character(ocr_items)


def pick_best_recommended_row(frame_bgr: np.ndarray, ocr_items=None):
    """由上到下选出第一个 3 位女武神全拥有的行；若都不满 3 位则退回拥有数最多且最靠上的行。"""
    candidates = []
    for row_idx, (y0, y1), apply_y in RECOMMEND_ROWS:
        owned = row_owned_valkyrie_count(frame_bgr, ocr_items, y0, y1)
        candidates.append((owned, row_idx, apply_y))
        if owned == 3:
            return owned, apply_y, row_idx
    if not candidates:
        return None
    best = max(candidates, key=lambda item: (item[0], -item[1]))
    return best


def _find_abyss_variant(role: str, profiles: dict) -> tuple[str, str] | None:
    """在指定角色的所有配置里优先找出深渊专用（mode == 'abyss'）变体。"""
    variants = profiles.get(role, {}).get("variants", {})
    for variant, cfg in variants.items():
        if cfg.get("mode") == "abyss":
            return role, variant
    return None


def _role_match_keys(role: str, profiles: dict) -> list[str]:
    """收集角色主名與深淵配置宣告的 OCR 容錯別名（如 孑遺千星 -> 子遺千星）。"""
    keys = [compare_key(role)]
    variants = profiles.get(role, {}).get("variants", {})
    for cfg in variants.values():
        if cfg.get("mode") != "abyss":
            continue
        for alias in cfg.get("aliases") or ():
            ak = compare_key(str(alias))
            if ak and ak not in keys:
                keys.append(ak)
    return [k for k in keys if k]


def resolve_captain_profile(captain_text: str, profiles: dict | None = None) -> tuple[str, str, str]:
    """根据编队界面的队长技描述匹配对应的深渊 CharacterCombat 脚本。"""
    catalog = profiles if profiles is not None else CHARACTER_PROFILES
    norm = normalize(captain_text or "")
    norm_key = compare_key(norm)

    # 1) 优先提取「XXX作为队长时」里的队长装甲名，避免被其他说明文字干扰。
    m = re.search(r"([^\s，,。:：]+?)作为队长时", norm)
    captain_name = m.group(1) if m else ""
    if captain_name:
        direct = _find_abyss_variant(captain_name, catalog)
        if direct:
            return *direct, f"精确匹配队长 {captain_name}"
        cap_key = compare_key(captain_name)
        for role in catalog:
            hit = _find_abyss_variant(role, catalog)
            if not hit:
                continue
            for role_key in _role_match_keys(role, catalog):
                if role_key == cap_key or (cap_key and cap_key in role_key) or (role_key and role_key in cap_key):
                    return *hit, f"模糊匹配队长 {captain_name} -> {role}"

    # 2) 若队长句式未抽到名称，扫描整段文本中是否出现已有深渊配置的角色名或别名。
    for role in catalog:
        hit = _find_abyss_variant(role, catalog)
        if not hit:
            continue
        for role_key in _role_match_keys(role, catalog):
            if role_key and role_key in norm_key:
                return *hit, f"文本匹配角色 {role}"

    # 3) 兜底：深渊 3 人编队一律优先走通用三人轮切，确保辅助上场挂易伤/脆弱/异常状态。
    fallback = _find_abyss_variant("通用队伍", catalog) or _find_abyss_variant("通用角色", catalog) or ("通用队伍", "abyss_rotate")
    return *fallback, f"未见专属配置（{captain_name or '未知队长'}），使用通用三人轮切"


class AbyssTeamSelect(CustomAction):
    """打开「女武神推荐」，由上到下选出三位女武神全有的阵容并动态切换对应战斗脚本。"""

    @staticmethod
    def _ocr(context, image, roi):
        result = context.run_recognition(
            "深渊-通用OCR",
            image,
            pipeline_override={"深渊-通用OCR": {"recognition": "OCR", "roi": roi, "expected": [".+"]}},
        )
        if not result or not result.hit:
            return []
        return [{"text": r.text, "box": list(r.box)} for r in (result.all_results or []) if getattr(r, "text", "")]

    @staticmethod
    def _click(context, x: int, y: int, wait_s: float = 0.8):
        context.run_action(
            "角色战斗-触摸",
            pipeline_override={"角色战斗-触摸": {"action": {"type": "Click", "param": {"target": [int(x), int(y), 1, 1]}}}},
        )
        time.sleep(wait_s)

    @staticmethod
    def _parse_params(argv) -> dict:
        raw_params = getattr(argv, "custom_action_param", None)
        if isinstance(raw_params, str):
            try:
                params = json.loads(raw_params or "{}")
            except json.JSONDecodeError:
                params = {}
        else:
            params = raw_params or {}
        return params if isinstance(params, dict) else {}

    def run(self, context, argv):
        try:
            params = self._parse_params(argv)
            return self._run(context, params)
        except Exception as exc:
            print(f"AbyssTeamSelect error: {type(exc).__name__}: {exc}", flush=True)
            return False

    def _dialog_open(self, context, image) -> bool:
        dialog_items = self._ocr(context, image, DIALOG_CHECK_ROI)
        text = normalize(" ".join(i["text"] for i in dialog_items))
        return any(marker in text for marker in DIALOG_MARKERS)

    def _open_dialog(self, context, controller):
        """打開「推薦陣容」彈窗並確保「完整度優先」為 ON，回傳最新截圖（失敗回傳 None）。"""
        image = controller.post_screencap().wait().get()
        if not self._dialog_open(context, image):
            self._click(context, *RECOMMEND_ENTRY_POINT, wait_s=1.2)
            for _ in range(2):
                image = controller.post_screencap().wait().get()
                if self._dialog_open(context, image):
                    break
                time.sleep(0.6)
            else:
                return None

        toggle_items = self._ocr(context, image, COMPLETENESS_TOGGLE_ROI)
        if any("OFF" in i["text"].upper() for i in toggle_items):
            self._click(context, *COMPLETENESS_TOGGLE_POINT, wait_s=0.8)
            image = controller.post_screencap().wait().get()
        return image

    def _close_dialog_if_open(self, context, controller):
        """若「推薦陣容」彈窗仍開啟則點右上角 X 關閉。"""
        image = controller.post_screencap().wait().get()
        if self._dialog_open(context, image):
            self._click(context, *RECOMMEND_CLOSE_POINT, wait_s=0.8)

    def _detail_dialog_open(self, context, image) -> bool:
        items = self._ocr(context, image, DETAIL_CHECK_ROI)
        text = normalize(" ".join(i["text"] for i in items))
        return any(marker in text for marker in DETAIL_DIALOG_MARKERS)

    def _check_row_weapons_complete(self, context, controller, apply_y: int) -> tuple[bool, int]:
        """點開該推薦列的「陣容查看」彈窗，確認 3 位女武神與 3 把武器皆無「未擁有」。"""
        self._click(context, DETAIL_TRIGGER_X, apply_y, wait_s=1.0)
        image = controller.post_screencap().wait().get()
        if not self._detail_dialog_open(context, image):
            time.sleep(0.5)
            image = controller.post_screencap().wait().get()
            if not self._detail_dialog_open(context, image):
                return False, -1

        weapon_ocr = self._ocr(context, image, DETAIL_WEAPON_OCR_ROI)
        equip_ocr = self._ocr(context, image, DETAIL_EQUIP_OCR_ROI)
        char_ocr = self._ocr(context, image, DETAIL_CHAR_OCR_ROI)
        missing_weapons = detail_missing_weapon_count(image, weapon_ocr)
        missing_char = detail_has_missing_character(char_ocr)
        missing_equip = detail_has_missing_equipment(equip_ocr)
        self._click(context, *DETAIL_CLOSE_POINT, wait_s=0.8)
        return (missing_weapons == 0 and not missing_char and not missing_equip), missing_weapons

    def _scan_candidates(self, context, controller, first_page_image, require_full_weapons: bool = True):
        """依「完整度優先 ON」順序掃描前兩頁，僅保留 3/3 角色與武器/聖痕皆齊全的候選列。"""
        min_completeness = int(getattr(self, "_min_completeness", MIN_COMPLETENESS))
        candidates = []
        image = first_page_image
        rank_idx = 0
        for page in range(2):
            if page == 1:
                controller.post_swipe(640, 520, 640, 260, 400).wait()
                time.sleep(0.8)
                image = controller.post_screencap().wait().get()
            ocr_items = self._ocr(context, image, [180, 190, 360, 410])
            comp_items = self._ocr(context, image, ROW_COMPLETENESS_ROI)
            for row_idx, (y0, y1), apply_y in RECOMMEND_ROWS:
                owned = row_owned_valkyrie_count(image, ocr_items, y0, y1)
                completeness = parse_row_completeness(comp_items, y0, y1)
                if owned < 3:
                    print(
                        f"AbyssTeamSelect: 第 {page + 1} 頁第 {row_idx} 隊缺角色（擁有 {owned}/3），跳過",
                        flush=True,
                    )
                    rank_idx += 1
                    continue

                if require_full_weapons and completeness is not None and completeness < min_completeness:
                    print(
                        f"AbyssTeamSelect: 第 {page + 1} 頁第 {row_idx} 隊完整度僅 {completeness}%（低於 {min_completeness}%），裝備/聖痕不全，跳過",
                        flush=True,
                    )
                    rank_idx += 1
                    continue

                if require_full_weapons and completeness != 100:
                    ok, missing_w = self._check_row_weapons_complete(context, controller, apply_y)
                    if not ok:
                        reason = f"缺 {missing_w} 把武器" if missing_w > 0 else "缺角色或聖痕/裝備不全"
                        print(
                            f"AbyssTeamSelect: 第 {page + 1} 頁第 {row_idx} 隊（完整度 {completeness}%）{reason}，跳過",
                            flush=True,
                        )
                        rank_idx += 1
                        continue

                candidates.append((owned, completeness if completeness is not None else -1, page, row_idx, apply_y, rank_idx))
                rank_idx += 1

        candidates.sort(key=lambda item: (-item[0], -item[1], item[5]))
        return candidates

    def _apply_candidate_row(self, context, controller, page: int, apply_y: int, current_page: int | None):
        """確保彈窗開啟並切到指定頁後點擊該列「一鍵編隊」。"""
        if current_page is None:
            image = self._open_dialog(context, controller)
            if image is None:
                return False
            current_page = 0
        if page == 1 and current_page == 0:
            controller.post_swipe(640, 520, 640, 260, 400).wait()
            time.sleep(0.8)
        elif page == 0 and current_page == 1:
            controller.post_swipe(640, 260, 640, 520, 400).wait()
            time.sleep(0.8)
        self._click(context, APPLY_BTN_X, apply_y, wait_s=1.5)
        return True

    def _select_fallback_preset(self, context, controller, preset_name: str = DEFAULT_FALLBACK_PRESET) -> bool:
        """從編隊介面點擊「預設隊伍」，捲動尋找並套用指定預設編隊（預設 K隊：時序之律者）。"""
        target_key = compare_key(preset_name)
        if not target_key:
            return False

        self._close_dialog_if_open(context, controller)
        self._click(context, *PRESET_ENTRY_POINT, wait_s=1.2)

        for swipe_idx in range(5):
            image = controller.post_screencap().wait().get()
            items = self._ocr(context, image, PRESET_LIST_ROI)
            for item in items:
                text_key = compare_key(item.get("text", ""))
                if text_key == target_key:
                    x, y, w, h = item["box"]
                    self._click(context, int(x + w / 2 + 80), int(y + h / 2 + 70), wait_s=0.6)
                    self._click(context, *PRESET_USE_POINT, wait_s=1.5)
                    print(f"AbyssTeamSelect: 已切換至預設編隊「{preset_name}」", flush=True)
                    return True
            if swipe_idx < 4:
                controller.post_swipe(640, 540, 640, 200, 450).wait()
                time.sleep(0.8)

        print(f"AbyssTeamSelect: 未能在預設隊伍中找到「{preset_name}」，返回沿用當前編隊", flush=True)
        self._click(context, *PRESET_BACK_POINT, wait_s=1.0)
        return False

    def _inspect_applied_team(self, context, controller):
        """讀取編隊介面的等級與隊長技能，回傳 (levels, role, variant, reason)。"""
        image = controller.post_screencap().wait().get()
        captain_items = self._ocr(context, image, CAPTAIN_SKILL_ROI)
        levels = parse_team_levels(captain_items)
        captain_text = " ".join(i["text"] for i in captain_items)
        role, variant, reason = resolve_captain_profile(captain_text)
        return levels, role, variant, reason

    def _is_current_team_locked(self, context, controller, image=None) -> bool:
        """檢查目前編隊是否存在記憶戰場「角色、裝備鎖定」標記。"""
        if image is None:
            image = controller.post_screencap().wait().get()
        if not isinstance(image, np.ndarray):
            return False
        lock_items = self._ocr(context, image, TEAM_LOCK_OCR_ROI)
        return team_has_locked_slot(lock_items)

    def _try_candidates(
        self,
        context,
        controller,
        candidates,
        current_page: int | None,
        min_level: int,
        label_prefix: str = "推薦陣容",
    ):
        """依序套用候選推薦陣容，排除已鎖定與未練隊伍，回傳 (levels, role, variant, reason) 或 None。"""
        best = None
        last_applied = None

        for owned, completeness, page, row_idx, apply_y, rank_idx in candidates[:MAX_TEAM_TRIALS]:
            if not self._apply_candidate_row(context, controller, page, apply_y, current_page):
                break
            current_page = None  # 點擊一鍵編隊後彈窗已關閉
            last_applied = (page, row_idx, apply_y)

            levels, role, variant, reason = self._inspect_applied_team(context, controller)
            if self._is_current_team_locked(context, controller):
                print(
                    f"AbyssTeamSelect: [{label_prefix}] 第 {page + 1} 頁第 {row_idx} 隊存在已鎖定角色/裝備，跳過",
                    flush=True,
                )
                continue
            if not is_team_built(levels, min_level=min_level):
                print(
                    f"AbyssTeamSelect: [{label_prefix}] 第 {page + 1} 頁第 {row_idx} 隊練度不足（等級 {levels}），跳過",
                    flush=True,
                )
                continue

            has_dedicated = role not in GENERIC_ROLES
            score = team_suitability_score(owned, levels, has_dedicated, rank_idx, min_level=min_level)
            print(
                f"AbyssTeamSelect: [{label_prefix}] 候選合格第 {page + 1} 頁第 {row_idx} 隊"
                f"（擁有 {owned}/3、完整度 {completeness}%、等級 {levels}、隊長 {role}/{variant}）",
                flush=True,
            )

            record = (score, page, row_idx, apply_y, levels, role, variant, reason)
            if best is None or score > best[0]:
                best = record

            if owned == 3 and is_team_built(levels, min_level=min_level):
                break

        if best is None:
            return None

        _, b_page, b_row, b_apply_y, levels, role, variant, reason = best
        if last_applied != (b_page, b_row, b_apply_y):
            print(
                f"AbyssTeamSelect: [{label_prefix}] 切回最佳候選第 {b_page + 1} 頁第 {b_row} 隊（等級 {levels}）",
                flush=True,
            )
            self._apply_candidate_row(context, controller, b_page, b_apply_y, current_page)
            levels, role, variant, reason = self._inspect_applied_team(context, controller)
        return levels, role, variant, reason

    def _select_unlocked_preset(
        self,
        context,
        controller,
        tried_keys: set[str],
        min_level: int,
    ):
        """掃描「預設隊伍」各分頁，尋找第一個未鎖定且有隊員的編隊並套用。"""
        self._close_dialog_if_open(context, controller)
        self._click(context, *PRESET_ENTRY_POINT, wait_s=1.2)
        in_preset_view = True
        backup = None  # (page, slot_idx, cx, cy, levels, role, variant, reason)
        last_applied_slot = None

        for page in range(3):
            if not in_preset_view:
                self._click(context, *PRESET_ENTRY_POINT, wait_s=1.2)
                in_preset_view = True
                for _ in range(page):
                    controller.post_swipe(640, 540, 640, 200, 450).wait()
                    time.sleep(0.8)
            elif page > 0:
                controller.post_swipe(640, 540, 640, 200, 450).wait()
                time.sleep(0.8)

            image = controller.post_screencap().wait().get()
            items = self._ocr(context, image, PRESET_LIST_ROI)

            for slot_idx, ((rx, ry, rw, rh), (cx, cy)) in enumerate(PRESET_CARD_REGIONS):
                card_items = []
                for item in items:
                    bx, by, bw, bh = item.get("box", (0, 0, 0, 0))
                    icx = bx + bw / 2.0
                    icy = by + bh / 2.0
                    if rx <= icx <= rx + rw and ry <= icy <= ry + rh:
                        card_items.append(item)
                if not card_items:
                    continue

                card_texts = [str(i.get("text", "") or "") for i in card_items]
                if not any("LV" in t.upper() for t in card_texts):
                    continue
                if team_has_locked_slot(card_items):
                    continue

                title_items = [
                    i for i in card_items if "LV" not in str(i.get("text", "") or "").upper()
                ]
                title_items.sort(key=lambda i: i.get("box", (0, 0, 0, 0))[1])
                title_text = title_items[0]["text"] if title_items else f"p{page}_s{slot_idx}"
                card_key = compare_key(title_text) or f"p{page}_s{slot_idx}"
                if card_key in tried_keys:
                    continue
                tried_keys.add(card_key)

                if not in_preset_view:
                    self._click(context, *PRESET_ENTRY_POINT, wait_s=1.2)
                    for _ in range(page):
                        controller.post_swipe(640, 540, 640, 200, 450).wait()
                        time.sleep(0.8)

                self._click(context, cx, cy, wait_s=0.6)
                self._click(context, *PRESET_USE_POINT, wait_s=1.5)
                in_preset_view = False
                last_applied_slot = (page, slot_idx)

                levels, role, variant, reason = self._inspect_applied_team(context, controller)
                if self._is_current_team_locked(context, controller):
                    print(
                        f"AbyssTeamSelect: 預設編隊「{title_text}」含已鎖定角色/裝備，跳過",
                        flush=True,
                    )
                    continue
                if levels and len(levels) < 2:
                    continue

                if is_team_built(levels, min_level=min_level):
                    print(
                        f"AbyssTeamSelect: 已切換至未鎖定預設編隊「{title_text}」（等級 {levels}）",
                        flush=True,
                    )
                    return levels, role, variant, reason
                if backup is None:
                    backup = (page, slot_idx, cx, cy, levels, role, variant, reason)

        if backup is not None:
            b_page, b_slot, b_cx, b_cy, levels, role, variant, reason = backup
            if last_applied_slot != (b_page, b_slot):
                if not in_preset_view:
                    self._click(context, *PRESET_ENTRY_POINT, wait_s=1.2)
                    in_preset_view = True
                else:
                    # 確保從第 0 頁開始翻頁
                    self._click(context, *PRESET_BACK_POINT, wait_s=0.8)
                    self._click(context, *PRESET_ENTRY_POINT, wait_s=1.2)
                for _ in range(b_page):
                    controller.post_swipe(640, 540, 640, 200, 450).wait()
                    time.sleep(0.8)
                self._click(context, b_cx, b_cy, wait_s=0.6)
                self._click(context, *PRESET_USE_POINT, wait_s=1.5)
                in_preset_view = False
                levels, role, variant, reason = self._inspect_applied_team(context, controller)
            if in_preset_view:
                self._click(context, *PRESET_BACK_POINT, wait_s=1.0)
            return levels, role, variant, reason

        if in_preset_view:
            self._click(context, *PRESET_BACK_POINT, wait_s=1.0)
        return None

    def _run(self, context, params=None):
        params = params or {}
        target_node = params.get("target_node") or TARGET_DYNAMIC_NODE
        stop_nodes = params.get("stop_nodes")
        min_level = int(params.get("min_level", MIN_BUILT_LEVEL))
        self._min_completeness = int(params.get("min_completeness", MIN_COMPLETENESS))
        require_full_weapons = bool(params.get("require_full_weapons", True))
        fallback_preset = str(params.get("fallback_preset") or DEFAULT_FALLBACK_PRESET)
        controller = context.tasker.controller

        chosen = None
        first_page_image = self._open_dialog(context, controller)
        if first_page_image is None:
            print("AbyssTeamSelect: 未能打开推荐阵容弹窗，嘗試切換預設編隊", flush=True)
        else:
            candidates = self._scan_candidates(
                context, controller, first_page_image, require_full_weapons=require_full_weapons
            )
            chosen = self._try_candidates(
                context, controller, candidates, current_page=1, min_level=min_level
            )

        if chosen is not None:
            levels, role, variant, reason = chosen
        else:
            print(
                f"AbyssTeamSelect: 無任何推薦陣容同時滿足「角色齊全＋武器齊全＋練度達標」，回退至預設編隊「{fallback_preset}」",
                flush=True,
            )
            self._select_fallback_preset(context, controller, fallback_preset)
            levels, role, variant, reason = self._inspect_applied_team(context, controller)

            if self._is_current_team_locked(context, controller):
                print(
                    f"AbyssTeamSelect: 預設編隊「{fallback_preset}」含已鎖定角色/裝備，嘗試其他預設編隊",
                    flush=True,
                )
                tried_keys = {compare_key(fallback_preset)} if compare_key(fallback_preset) else set()
                preset_hit = self._select_unlocked_preset(context, controller, tried_keys, min_level)
                if preset_hit is not None:
                    levels, role, variant, reason = preset_hit
                elif require_full_weapons:
                    print(
                        "AbyssTeamSelect: 無未鎖定預設編隊，嘗試放寬武器完整度重新篩選推薦陣容",
                        flush=True,
                    )
                    relaxed_img = self._open_dialog(context, controller)
                    if relaxed_img is not None:
                        relaxed_candidates = self._scan_candidates(
                            context, controller, relaxed_img, require_full_weapons=False
                        )
                        relaxed_hit = self._try_candidates(
                            context,
                            controller,
                            relaxed_candidates,
                            current_page=1,
                            min_level=min_level,
                            label_prefix="放寬武器推薦",
                        )
                        if relaxed_hit is not None:
                            levels, role, variant, reason = relaxed_hit

                if self._is_current_team_locked(context, controller):
                    print(
                        "AbyssTeamSelect: 所有預設與推薦編隊皆含已鎖定角色/裝備，停止出擊避免死循環",
                        flush=True,
                    )
                    return False

        print(f"AbyssTeamSelect: 最終採用 -> {role}/{variant}，等級 {levels}（{reason}）", flush=True)

        action_param = {
            "character": role,
            "variant": variant,
            "confirmed_signet": "",
            "cycles_per_run": 15,
        }
        if isinstance(stop_nodes, (list, tuple)) and stop_nodes:
            action_param["stop_nodes"] = list(stop_nodes)

        context.override_pipeline({
            target_node: {
                "action": {
                    "type": "Custom",
                    "param": {
                        "custom_action": "CharacterCombat",
                        "custom_action_param": action_param,
                    },
                }
            }
        })
        return True
