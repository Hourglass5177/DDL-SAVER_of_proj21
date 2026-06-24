"""Boundary for LMCache-derived data-plane work.

LMCache is Apache-2.0 licensed. Code placed under this package must either be
a thin adapter around the installed LMCache package or a clearly attributed,
minimal derivative needed by SAVER-native v2. Keeping this boundary explicit
prevents the project from becoming a black-box LMCache plugin and makes the
competition disclosure straightforward.
"""

LM_CACHE_DERIVED_NOTICE = (
    "This package is reserved for minimal Apache-2.0 LMCache-derived "
    "data-plane adapters used by SAVER-native v2."
)
