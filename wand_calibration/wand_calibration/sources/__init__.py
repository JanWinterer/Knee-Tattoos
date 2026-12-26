"""Where a leg's measurements come from. A source is one function, (Procedure) -> Recording, in SOURCES; the calibration
sees only the Recording. To add a source: one file here, one line below."""

from __future__ import annotations

from collections.abc import Callable

from wand_calibration.procedure import Procedure, ProcedureError
from wand_calibration.recording import Recording
from wand_calibration.sources import files, simulator

SOURCES: dict[str, Callable[[Procedure], Recording]] = {
    'simulator': simulator.record,  # a simulated leg, touched by the virtual wand
    'files': files.record,  # tables of points: CSV, TSV, JSON, NPZ files, or rows given directly
}


def record(procedure: Procedure) -> Recording:
    """The measurements the procedure's source gives."""
    kind = procedure.source['kind']
    if kind not in SOURCES:
        raise ProcedureError(f'source kind {kind!r}: expected one of {", ".join(SOURCES)}')
    return SOURCES[kind](procedure)
