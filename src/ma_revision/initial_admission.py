"""Initialisation and pre-takeoff admission (Analysis.pdf section 4.12F).

Every safety claim in the paper is conditional on *initial admission*: the
architecture only guarantees anything once it holds a certified continuation,
and it acquires the first one before the mission starts. The manuscript had
stated that admission exists and that failure raises an error, but never how
often it fails, how long it takes, or what happens when it does.

Admission is fail-closed. If no plan can be built the simulator raises
``RobustAdmissionError`` *before* the first command is applied, so a rejected
initial state produces no trajectory at all rather than an uncertified one.
That is the behaviour this module measures rather than asserts.

Seven distinct gates can reject a scenario before execution. They are reported
separately because they fail for different reasons and a reader should not have
to guess which one bound.

One of them does not raise ``RobustAdmissionError``. The terminal hover set is
certified first, and an inadmissible one raises a plain ``ValueError`` from a
different site. The first execution of this campaign found that gate accounting
for every rejection observed, initially landing in the unclassified bucket --
which is why the unclassified bucket exists rather than a permissive default
that would have silently absorbed it into a neighbouring category.
"""

from __future__ import annotations

from typing import Any, Mapping

#: Gate identifier -> (substring of the raised message, what it means).
#: Ordered from the cheapest structural check to the most expensive
#: construction, which is also the order the simulator applies them.
ADMISSION_GATES: dict[str, dict[str, str]] = {
    "terminal_set_inadmissible": {
        "match": "goal hover terminal set is not admissible",
        "meaning": (
            "the goal hover terminal set cannot be certified under the declared "
            "uncertainty: the terminal dynamics or the actuator bounds fail, so "
            "there is no invariant set for a stopping continuation to end in"
        ),
        "source": "multi_uav.py:3024",
    },
    "measurement_outside_certified_set": {
        "match": "initial measurement is outside the robust certified set",
        "meaning": (
            "the initial measurement, inflated by the measurement-error bound, "
            "does not lie inside the robust certified set"
        ),
        "source": "multi_uav.py:3238",
    },
    "input_polytope_infeasible": {
        "match": "initial augmented input polytope is infeasible",
        "meaning": (
            "no command satisfies the barrier rows together with the magnitude "
            "and rate boxes at the initial state"
        ),
        "source": "multi_uav.py:3504",
    },
    "outside_predecessor_set": {
        "match": "initial state is outside the one-step predecessor set",
        "meaning": (
            "no admissible command keeps the successor inside the certified set "
            "for one sample"
        ),
        "source": "multi_uav.py:3519",
    },
    "no_stopping_plan": {
        "match": "initial state has no finite-horizon stopping plan",
        "meaning": (
            "no finite-horizon stopping continuation exists from the initial "
            "state; this is the plan the coordinated prefix is later built on"
        ),
        "source": "multi_uav.py:3411",
    },
    "no_backup_plan": {
        "match": "initial state has no finite-horizon backup plan",
        "meaning": (
            "the non-coordinated backup configuration could not build its "
            "startup plan"
        ),
        "source": "multi_uav.py:3547",
    },
    "no_coordinated_plan": {
        "match": "initial state has no pre-takeoff coordinated backup plan",
        "meaning": (
            "a stopping continuation exists but no coordinated prefix could be "
            "certified on top of it, usually because the terminal hover "
            "geometry cannot be separated"
        ),
        "source": "multi_uav.py:3438",
    },
}

#: A rejection whose message matches no declared gate. Reported rather than
#: silently folded into one of the known categories.
UNCLASSIFIED = "unclassified_admission_failure"

#: Not an admission outcome at all: the route contract could not be generated,
#: so no initial state was ever offered to the controller. Counting these as
#: admission failures would attribute a route-planning limitation to the
#: certificate.
NOT_OFFERED = "contract_not_generated"

#: Two samples: long enough to build the startup plan and apply the first
#: command, short enough that the mission itself is not being measured.
PROBE_DURATION_SECONDS = 0.04

#: Where the construction time is recorded by the frozen analyser.
STARTUP_TIME_METRIC = "coordinated_startup_plan_ms"


def classify_rejection(message: str) -> str:
    """Map a ``RobustAdmissionError`` message onto a declared gate."""

    for gate, entry in ADMISSION_GATES.items():
        if entry["match"] in message:
            return gate
    return UNCLASSIFIED


def is_admission_failure(exception_text: str) -> bool:
    """True when the text names a pre-execution admission rejection.

    Most gates raise ``RobustAdmissionError``. The terminal-set gate raises a
    plain ``ValueError``, so matching on the exception type alone would
    misclassify it; the declared gate messages are consulted as well.
    """

    if "RobustAdmissionError" in exception_text:
        return True
    return any(
        entry["match"] in exception_text for entry in ADMISSION_GATES.values()
    )


def admission_outcome(row: Mapping[str, Any]) -> str:
    """The admission outcome of one attempted initial state.

    ``admitted`` means the controller held a certified continuation and applied
    at least one command. Anything else is named.
    """

    if not row.get("contract_generated", True):
        return NOT_OFFERED
    exception = row.get("exception")
    if not exception:
        return "admitted"
    if is_admission_failure(str(exception)):
        return classify_rejection(str(exception))
    return UNCLASSIFIED


def declared_gates() -> tuple[str, ...]:
    return tuple(ADMISSION_GATES)


def gate_documentation() -> str:
    """A stable prose block for the campaign record."""

    lines = ["Pre-takeoff admission gates, in the order the simulator applies them:"]
    for index, (gate, entry) in enumerate(ADMISSION_GATES.items(), start=1):
        lines.append(f"{index}. {gate} ({entry['source']}): {entry['meaning']}.")
    lines.append(
        "All seven reject before any command is applied, so a rejected initial "
        "state yields no trajectory rather than an uncertified one. Six raise "
        "RobustAdmissionError; the terminal-set gate raises a plain ValueError "
        "from a separate site and is matched by message."
    )
    return "\n".join(lines)
