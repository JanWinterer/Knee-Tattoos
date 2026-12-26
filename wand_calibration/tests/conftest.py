import pytest

from wand_calibration.procedure import Procedure, procedure_from_dict

STANDIN = {'kind': 'simulator', 'body': 'standin_000'}  # needs no licensed model
SHORT = {'poses': [{}, {'knee': 80}, {'knee': 20, 'hip': 40}], 'seconds_per_move': 0.8}


def standin_procedure(**settings) -> Procedure:
    """A Procedure on the stand-in body, tracked through a short list of poses unless told otherwise."""
    source = {**STANDIN, **settings.pop('source', {})}
    return procedure_from_dict({'source': source, 'tracking': SHORT, **settings})


@pytest.fixture
def standin():
    """settings -> a Procedure (standin_procedure)."""
    return standin_procedure
