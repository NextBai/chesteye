"""計分格式契約：提交檔必須是 Kaggle 會按 all-points mAP@IoU>0.4 讀的東西。

本倉沒有 test GT，因此**算不出** mAP；能算的是格式本身。這份測試用隨附的
FINAL 提交檔（`docs/evidence/sub_wbf7_raretta_iou025.csv`，公榜 0.253／私榜
0.274）當真實輸入，檢查四件事：

1. 每列 token 數是 6 的倍數（類別、信心、四座標）；
2. 類別碼落在 0–14，且 14 只以佔位列出現（不會混進真的有框的列）；
3. 佔位框 `0 0 1 1` 的面積是 1 px²，與任何病灶框都不可能達到 IoU 0.4——
   這是它能安全當成「無病灶」訊號的原因；
4. 座標是原圖像素等級（數值可超過 1024），不是 canvas 歸一化值。

第 4 點是當年 0.06 LB 事故的防線，詳細背景見 `docs/negative-results.md` §7。
"""
from __future__ import annotations

from _contract import evidence_rows, read_text
from src.detect.prediction_string import NO_FINDING_ROW, parse

SCORING_IOU = 0.4          # docs/results.md §1：mAP @ IoU > 0.4
MAX_REAL_CLASS = 13        # class 0–13 計分
PLACEHOLDER_CLASS = 14


def test_every_row_is_a_multiple_of_six_tokens() -> None:
    bad = [(iid, len(ps.split())) for iid, ps in evidence_rows()
           if len(ps.split()) % 6 or not ps.strip()]
    assert not bad, f"PredictionString 欄數不是 6 的倍數：{bad[:5]}"


def test_class_ids_stay_in_range_and_14_only_as_placeholder() -> None:
    offenders: list[str] = []
    for iid, ps in evidence_rows():
        boxes = parse(ps)
        for b in boxes:
            cls = int(b[0])
            if cls > PLACEHOLDER_CLASS:
                offenders.append(f"{iid} 類別 {cls} 超出 0–14")
            if cls == PLACEHOLDER_CLASS and not (len(boxes) == 1 and ps == NO_FINDING_ROW):
                offenders.append(f"{iid} 把佔位類別混進真實框列")
    assert not offenders, "\n".join(offenders[:5])


WBF_MEMBERS = 7            # FINAL = 7-way WBF（docs/results.md §3）


def test_real_boxes_have_valid_geometry_and_confidence() -> None:
    """座標必須嚴格排序；信心 >0，且**可以超過 1**。

    超過 1 不是 bug：WBF 把同聚類內各模型的信心相加再除以懲罰係數，FINAL 是 7-way，
    所以欄位語意是「排序用的分數」而非概率。`docs/results.md` §5 特別把這點寫下來，
    並警告別再拿它去算概率相關的損失——這條斷言就是那個警告的可執行版本。
    """
    bad: list[str] = []
    for iid, ps in evidence_rows():
        for b in parse(ps):
            conf, x1, y1, x2, y2 = (float(t) for t in b[1:])
            if not 0.0 < conf <= WBF_MEMBERS:
                bad.append(f"{iid} 信心 {conf} 不在 (0, {WBF_MEMBERS}]")
            if not (x1 < x2 and y1 < y2):
                bad.append(f"{iid} 框座標未排序或退化：{b[1:]}")
    assert not bad, "\n".join(bad[:5])


def test_confidence_above_one_is_present_and_documented() -> None:
    """若某天所有信心都 ≤1，代表融合方式變了，文件 §5 的說明就得跟著改。"""
    over = [float(b[1]) for _, ps in evidence_rows() for b in parse(ps) if float(b[1]) > 1.0]
    assert over, "提交檔已無 >1 的信心，docs/results.md §5 的 WBF 加總說明需重寫"
    assert max(over) <= WBF_MEMBERS
    assert "1.5405" in read_text("docs/results.md"), "WBF 信心上限的實測值與文件不一致"



def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union else 0.0


def test_placeholder_box_cannot_ever_reach_the_scoring_iou() -> None:
    """佔位框 `0 0 1 1` 只佔 1 px²——與任何真實框的 IoU 都遠低於 0.4。

    這正是它能安全當成「無病灶」訊號的條件：它永遠不會被當成一次命中。
    """
    assert parse(NO_FINDING_ROW) == []          # 對本倉解析器而言它是「無框」
    toks = NO_FINDING_ROW.split()
    assert [float(t) for t in toks[2:]] == [0.0, 0.0, 1.0, 1.0]
    dummy = (0.0, 0.0, 1.0, 1.0)
    for real in [(0.0, 0.0, 200.0, 300.0), (1400.0, 900.0, 1600.0, 1100.0), (0.0, 0.0, 2.0, 2.0)]:
        assert _iou(dummy, real) < SCORING_IOU, f"佔位框與 {real} 的 IoU 過高，會被誤計為命中"



def test_coordinates_are_original_pixel_scale_not_canvas() -> None:
    """至少有一批框的座標超過 1024——證明輸出的是原圖像素而非 canvas 值。"""
    beyond = sum(1 for _, ps in evidence_rows()
                 for b in parse(ps) if max(float(t) for t in b[3:]) > 1024.0)
    total = sum(len(parse(ps)) for _, ps in evidence_rows())
    assert beyond > 1000, f"只有 {beyond}/{total} 個框超過 1024 px，疑似又被投影到 canvas"


def test_only_scored_classes_appear_in_real_rows() -> None:
    seen = {int(b[0]) for _, ps in evidence_rows() for b in parse(ps)}
    assert seen and seen <= set(range(MAX_REAL_CLASS + 1)), f"出現不该計分的類別：{seen}"
