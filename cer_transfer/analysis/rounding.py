"""Rounding rule of the ICML 2027 tables: value +- standard deviation.

The standard deviation keeps two significant digits if its leading digit is 1 or 2, else
one; the value is given to the same decimal place. Without a spread (one model, or a
reference that does not depend on a trained model) the value gets the default number of
decimals of its column. Output is siunitx \\num{...}, as everywhere in the paper.

    pm(23.75, 1.51)  -> "\\num{23.8 \\pm 1.5}"
    pm(774.7, 39.3)  -> "\\num{770 \\pm 40}"
    pm(35.26, 9.96)  -> "\\num{35 \\pm 10}"
    pm(15.63, None)  -> "\\num{15.6}"
"""

from __future__ import annotations

import math


def decimals(std: float) -> int | None:
    """Decimal place of the rule for this standard deviation (negative: tens, hundreds)."""
    if std is None or not math.isfinite(std) or std <= 0:
        return None
    e = math.floor(math.log10(std))
    sig = 2 if std / 10**e < 3 else 1
    dec = sig - 1 - e
    if round(std, dec) >= 10 ** (e + 1):  # rounding moved the leading digit: 9.96 -> 10
        dec = 1 - (e + 1)  # leading digit now 1: two significant digits
    return dec


def fmt(v: float, dec: int) -> str:
    """v rounded to dec decimal places (dec <= 0: an integer, rounded to tens etc.)."""
    if not math.isfinite(v):
        return ""
    return f"{round(v, dec):.0f}" if dec <= 0 else f"{v:.{dec}f}"


def pm(value: float, std: float | None, default_dec: int = 1, max_dec: int | None = None) -> str:
    """\\num{value \\pm std} by the rule, or \\num{value} with default_dec decimals.

    max_dec caps the decimals at the resolution of the measurement (e.g. a median read from
    histogram bins): a spread below it is shown at that resolution, not with more digits."""
    if not math.isfinite(value):
        return ""
    dec = decimals(std) if std is not None else None
    if dec is None:
        return f"\\num{{{fmt(value, default_dec)}}}"
    if max_dec is not None and dec > max_dec:
        dec = max_dec
        if round(std, dec) == 0:  # spread below the resolution
            return f"\\num{{{fmt(value, dec)}}}"
    return f"\\num{{{fmt(value, dec)} \\pm {fmt(std, dec)}}}"
