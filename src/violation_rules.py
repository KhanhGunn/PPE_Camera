"""Luật báo vi phạm liên tục 3 giây theo từng track người (UNIFORM_REQUIREMENTS Mục 6 & Guide Mục 9.4)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass
class TrackObservation:
    """Một lần quan sát một người (track) tại một thời điểm trong video."""

    frame_idx: int
    sec: float
    box: tuple[int, int, int, int]
    area: float
    preds: dict[str, str]
    crop_bgr: Any = None


@dataclass
class ViolationEvent:
    """Một sự kiện vi phạm liên tục >= min_duration_sec (Mục 9.4 & Yêu cầu Mục 6)."""

    track_id: int
    item: str
    value: str
    start_sec: float
    end_sec: float
    duration_s: float
    best_obs: TrackObservation


def evaluate_track_streaks(
    track_id: int,
    observations: list[TrackObservation],
    violations_cfg: dict[str, set[str]],
    min_duration_sec: float = 3.0,
    ignore_na: bool = True,
) -> tuple[list[ViolationEvent], dict[int, list[str]]]:
    """Áp luật 3 giây cho từng món trên 1 track, trả về sự kiện vi phạm & frame vi phạm.

    Theo `UNIFORM_REQUIREMENTS` (Mục 6):
    - Khung `"na"` KHÔNG làm ngắt chuỗi vi phạm và KHÔNG được tính vào thời lượng chuỗi.
    - Khung `"đạt"` chen giữa sẽ ngắt chuỗi hiện tại.
    - Một chuỗi dài chỉ báo 1 lần khi tổng thời lượng quan sát vi phạm (không tính khoảng `"na"`) >= `min_duration_sec`.
    """
    ordered = sorted(observations, key=lambda o: (o.sec, o.frame_idx))
    events: list[ViolationEvent] = []
    active_at_frame: dict[int, list[str]] = {}

    for item, bad_values in violations_cfg.items():
        streak: list[TrackObservation] = []
        valid_duration = 0.0
        saw_na_since_last_bad = False

        def flush_streak() -> None:
            nonlocal valid_duration
            if streak and valid_duration >= min_duration_sec:
                best_obs = max(streak, key=lambda o: o.area)
                dominant_val = Counter(o.preds[item] for o in streak).most_common(1)[0][0]
                events.append(
                    ViolationEvent(
                        track_id=track_id,
                        item=item,
                        value=dominant_val,
                        start_sec=streak[0].sec,
                        end_sec=streak[-1].sec,
                        duration_s=round(valid_duration, 2),
                        best_obs=best_obs,
                    )
                )
                for obs in streak:
                    active_at_frame.setdefault(obs.frame_idx, []).append(item)

        for obs in ordered:
            val = obs.preds.get(item, "na")
            if ignore_na and val == "na":
                if streak:
                    saw_na_since_last_bad = True
                continue
            if val in bad_values:
                if not streak:
                    streak = [obs]
                    valid_duration = 0.0
                else:
                    if not saw_na_since_last_bad:
                        valid_duration += max(0.0, obs.sec - streak[-1].sec)
                    streak.append(obs)
                saw_na_since_last_bad = False
            else:
                flush_streak()
                streak = []
                valid_duration = 0.0
                saw_na_since_last_bad = False
        flush_streak()

    events.sort(key=lambda e: (e.start_sec, e.track_id, e.item))
    return events, active_at_frame
