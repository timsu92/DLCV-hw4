"""幾何 self-ensemble TTA 與多模型 ensemble。

視圖以 D4 二面體群表示：每個視圖是 (hflip, vflip, transpose) 三個布林的組合，共 8 種。
- transpose 會把「垂直」紋理轉成「水平」。雨條有方向先驗（離垂直 ≤15°，訓練亦排除 90° 旋轉），
  故雨只用「不含 transpose」的 4 個視圖；雪各向同性，用完整 8 個視圖。
- 反運算 = 把 forward 的三步「反序」套回（每步皆自反），確保輸出對齊回原座標。
"""
import itertools
import torch


# (hflip, vflip, transpose)
_VIEWS_X8 = list(itertools.product([False, True], repeat=3))          # 8 視圖（雪）
_VIEWS_X4 = [(h, v, t) for (h, v, t) in _VIEWS_X8 if not t]           # 4 視圖（雨，保留垂直先驗）

# 向後相容：舊的純翻轉 4-view TTA
_FLIPS = [(), (-1,), (-2,), (-1, -2)]


def _apply_view(x, view):
    h, v, t = view
    if h:
        x = torch.flip(x, (-1,))
    if v:
        x = torch.flip(x, (-2,))
    if t:
        x = torch.transpose(x, -2, -1)
    return x


def _invert_view(y, view):
    h, v, t = view
    if t:
        y = torch.transpose(y, -2, -1)
    if v:
        y = torch.flip(y, (-2,))
    if h:
        y = torch.flip(y, (-1,))
    return y


@torch.no_grad()
def _ensemble_over_views(model, x, views):
    acc = torch.zeros_like(x)
    for view in views:
        yi = model(_apply_view(x, view))["out"]
        acc += _invert_view(yi, view)
    return acc / len(views)


@torch.no_grad()
def tta_forward(model, x):
    """舊行為：4-view 翻轉平均（向後相容用）。"""
    acc = torch.zeros_like(x)
    for dims in _FLIPS:
        xi = torch.flip(x, dims) if dims else x
        yi = model(xi)["out"]
        yi = torch.flip(yi, dims) if dims else yi
        acc += yi
    return acc / len(_FLIPS)


@torch.no_grad()
def choose_views(cls_logits):
    """從 prompt 分類頭的 logits 決定要用哪組幾何視圖。

    約定（見 data/dataset.py 的 _WEATHER）：index 0 = rain，index 1 = snow。

    回傳 _VIEWS_X4（雨，排除 transpose 以保留垂直雨條先驗）
    或   _VIEWS_X8（雪，各向同性，用完整 8 視圖）。

    TODO(user): 在這裡實作決策邏輯。可考慮的取捨：
      - 直接 argmax：簡單，但 cls 頭在某些圖上可能不準。
      - softmax 信心門檻：只有「很確定是雪」才開 x8 旋轉，否則退回雨的安全 x4。
        （押錯邊把雨圖加旋轉視圖會傷 PSNR，故偏保守通常較安全。）
      - cls_logits 形狀為 (B, 2)，此處 B=1。

    本實作採「偏保守」策略：雨圖被誤加旋轉視圖（模型沒見過水平雨）的代價，
    遠大於雪圖少用幾個視圖的損失。故只有在「很確定是雪」（P(snow) > 門檻）時才開 x8，
    其餘（含不確定）一律退回雨的安全 x4。
    """
    p_snow = torch.softmax(cls_logits, dim=1)[0, 1].item()   # index 1 = snow
    return _VIEWS_X8 if p_snow > 0.7 else _VIEWS_X4


@torch.no_grad()
def self_ensemble_forward(model, x):
    """天氣分流的幾何 self-ensemble：先廉價偵測天氣，再選視圖集做平均。"""
    cls_logits = model(x)["cls_logits"]          # 一次前向取得天氣判斷
    views = choose_views(cls_logits)
    return _ensemble_over_views(model, x, views)


@torch.no_grad()
def ensemble_forward(models, x, tta=True):
    """多模型集成：對每個模型做 self-ensemble（或關閉 TTA）後平均。"""
    acc = torch.zeros_like(x)
    for m in models:
        acc += self_ensemble_forward(m, x) if tta else m(x)["out"]
    return acc / len(models)
