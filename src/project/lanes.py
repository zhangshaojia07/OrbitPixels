"""Keplerian orbital radius scaling: R(t) = R0 * (v0 / omega(t))^(2/3)."""

from __future__ import annotations


def radius(R0, omega, v0):
    return R0 * (v0 / omega) ** (2.0 / 3.0)
