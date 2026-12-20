#!/usr/bin/env python3
"""
Heat Index Outdoor Activity Safety Planner
Computes heat index (feels-like) from temperature and humidity, then rates outdoor activity safety with hydration and rest-cycle guidance for Indian summers.

Author: Shabd Vyas — AI Engineer
Website: https://shabdvyas.in
LinkedIn: https://www.linkedin.com/in/shabdvyas

Stdlib only. Run `python3 heat_index_outdoor_activity_safety_planner.py` for a non-interactive demo.
Note: general safety guidance, not medical advice; follow local heat warnings.
"""
from __future__ import annotations

import argparse
import math
import statistics
from dataclasses import dataclass, field
from typing import Iterable, Sequence


# ---------------------------------------------------------------------------
# Small shared helpers (kept dependency-free on purpose)
# ---------------------------------------------------------------------------

def clamp(value: float, low: float, high: float) -> float:
    """Return *value* limited to the inclusive [low, high] range."""
    return max(low, min(high, value))


def pct(part: float, whole: float) -> float:
    """Percentage of *part* in *whole*; 0.0 when whole is zero."""
    return 0.0 if whole == 0 else 100.0 * part / whole


def inr(amount: float) -> str:
    """Format an amount in Indian style, e.g. Rs 12,34,567."""
    sign = "-" if amount < 0 else ""
    whole = int(round(abs(amount)))
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return f"{sign}Rs {s}"


def num(value: float, digits: int = 1) -> str:
    """Compact number formatting without trailing noise."""
    return f"{value:,.{digits}f}"


def bar(label: str, value: float, maximum: float, width: int = 28) -> str:
    """One ASCII bar row, scaled against *maximum*."""
    filled = 0 if maximum <= 0 else int(round(width * clamp(value / maximum, 0, 1)))
    return f"  {label:<26} {'#' * filled}{'.' * (width - filled)} {num(value)}"


def score_band(score: float) -> str:
    """Human label for a 0-100 score."""
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 55:
        return "Fair - room to improve"
    if score >= 40:
        return "Needs attention"
    return "Action needed"


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def median(values: Sequence[float]) -> float:
    return statistics.median(values) if values else 0.0


@dataclass
class Report:
    """Structured result returned by analyze()."""

    title: str
    rows: list[tuple[str, str]] = field(default_factory=list)
    chart: list[tuple[str, float]] = field(default_factory=list)
    score: float = 0.0
    recommendations: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = ["=" * 68, self.title, "=" * 68]
        for key, value in self.rows:
            lines.append(f"  {key:<34} {value}")
        if self.chart:
            lines.append("-" * 68)
            top = max(v for _, v in self.chart) or 1.0
            lines.extend(bar(k, v, top) for k, v in self.chart)
        lines.append("-" * 68)
        lines.append(f"  Overall score: {self.score:.0f}/100  ({score_band(self.score)})")
        if self.recommendations:
            lines.append("  Recommendations:")
            lines.extend(f"   - {r}" for r in self.recommendations)
        return "\n".join(lines)


def validate_positive(**values: float) -> None:
    """Raise ValueError naming the first non-positive input."""
    for name, value in values.items():
        if value is None or (isinstance(value, (int, float)) and value < 0):
            raise ValueError(f"{name} must not be negative, got {value!r}")


def heat_index_c(temp_c: float, humidity_pct: float) -> float:
    """Rothfusz regression (computed in F, returned in C)."""
    t = temp_c * 9 / 5 + 32
    r = humidity_pct
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r
          - 0.00683783 * t * t - 0.05481717 * r * r + 0.00122874 * t * t * r
          + 0.00085282 * t * r * r - 0.00000199 * t * t * r * r)
    return (hi - 32) * 5 / 9


def risk_band(hi: float) -> tuple[str, str]:
    if hi < 32:
        return "Low", "normal activity, drink to thirst"
    if hi < 39:
        return "Moderate", "45 min activity / 15 min shade rest"
    if hi < 46:
        return "High", "30 min activity / 30 min shade rest"
    if hi < 52:
        return "Very high", "15 min light activity / 45 min rest"
    return "Extreme", "postpone outdoor activity"


def analyze(temp_c: float = 38, humidity_pct: float = 55,
            duration_min: int = 90, intensity: str = "moderate",
            hourly=None) -> Report:
    """Assess outdoor activity safety in hot, humid weather."""
    validate_positive(duration_min=duration_min)
    hi = heat_index_c(temp_c, humidity_pct)
    band, cycle = risk_band(hi)
    rate = {"light": 0.5, "moderate": 0.8, "vigorous": 1.1}.get(intensity)
    if rate is None:
        raise ValueError("intensity must be light/moderate/vigorous")
    water_l = rate * duration_min / 60 * (1.3 if hi > 39 else 1.0)
    rows = [("Air temperature", f"{temp_c} C"), ("Humidity", f"{humidity_pct}%"),
            ("Heat index (feels like)", f"{hi:.1f} C"),
            ("Risk band", band), ("Work/rest guidance", cycle),
            ("Planned duration", f"{duration_min} min ({intensity})"),
            ("Water to carry/drink", f"~{water_l:.1f} litres")]
    chart = [("Temperature", temp_c), ("Heat index", hi)]
    if hourly:
        rows.append(("Hourly feels-like", ""))
        for hour, t, rh in hourly:
            h = heat_index_c(t, rh)
            rows.append((f"  {hour}", f"{h:.0f} C - {risk_band(h)[0]}"))
            chart.append((hour, h))
        safest = min(hourly, key=lambda x: heat_index_c(x[1], x[2]))
        rows.append(("Safest window", safest[0]))
    score = clamp(100 - max(0, hi - 30) * 4, 0, 100)
    recs = ["Pre-hydrate, carry ORS/electrolytes for sessions over 60 minutes.",
            "Wear light, loose clothing and a cap; use shade breaks.",
            "Dizziness, nausea or stopped sweating = stop, cool down, seek help."]
    if band in ("Very high", "Extreme"):
        recs.insert(0, "Shift activity to early morning or after sunset.")
    return Report("Heat safety plan", rows, chart, score, recs)


def demo_reports() -> list[Report]:
    day = [("06:00", 29, 70), ("09:00", 34, 55), ("12:00", 39, 42),
           ("15:00", 41, 38), ("18:00", 36, 48), ("20:00", 32, 60)]
    return [analyze(hourly=day),
            analyze(temp_c=31, humidity_pct=45, duration_min=45, intensity="light"),
            analyze(temp_c=43, humidity_pct=30, duration_min=120, intensity="vigorous")]

def demo() -> None:
    """Run built-in example scenarios (no keyboard input needed)."""
    print("Heat Index Outdoor Activity Safety Planner - demo scenarios\n")
    for report in demo_reports():
        print(report.render())
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Computes heat index (feels-like) from temperature and humidity, then rates outdoor activity safety with hydration and rest-cycle guidance for Indian summers.")
    parser.add_argument("--demo", action="store_true",
                        help="run the built-in demo (this is also the default)")
    parser.parse_args()
    demo()


if __name__ == "__main__":
    main()
