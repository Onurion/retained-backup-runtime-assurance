r"""Emitting text into LaTeX safely.

Two defects reached the compiled manuscript through the same mechanism: a
literal ``%`` in generated output. LaTeX reads it as a comment start and
silently discards the rest of the source line.

* ``analyze_sitl_validation.py`` wrote ``plant mass +10 %`` as a table cell.
  The row lost its remaining columns *and* its terminating ``\\``, so three
  parameter sweeps merged into one row printing only the last one's numbers.
* ``analyze_route_sensitivity.py`` formatted a rate with ``:.0%``, which
  produces ``(0%)``. The rest of that verdict sentence never reached the page.

Neither was caught by the test suite, the regeneration pipeline, or artifact
validation, because all three read the data or the source rather than the
typeset document. This module exists so that generators cannot reintroduce the
class, and ``validate_artifacts.check_unescaped_percent`` exists to catch it if
they somehow do.
"""

from __future__ import annotations

__all__ = ["latex_text", "percent"]


def latex_text(value: str) -> str:
    r"""Escape a human-readable string for use in LaTeX body text.

    Only ``%`` is escaped, and only outside math mode: the labels this project
    emits legitimately contain fragments such as ``s$^{-1}$``, and escaping
    inside those would corrupt them. Other special characters are not escaped
    because the generators deliberately emit markup -- captions contain
    ``\emph`` and cells contain ``$...$`` -- so a blanket escape would break
    far more than it fixed.
    """

    out: list[str] = []
    in_math = False
    for character in value:
        if character == "$":
            in_math = not in_math
            out.append(character)
        elif character == "%" and not in_math:
            out.append(r"\%")
        else:
            out.append(character)
    return "".join(out)


def percent(fraction: float, digits: int = 0) -> str:
    r"""Format a fraction as a percentage with an escaped sign.

    Python's ``format(x, '.0%')`` emits a bare ``%``, which is the exact defect
    this module exists to prevent. Call this instead.
    """

    return f"{100.0 * fraction:.{digits}f}\\%"
