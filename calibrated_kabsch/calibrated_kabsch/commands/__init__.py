"""One file per command: HELP, add_arguments(parser) and run(args). To add a command, write the file and list it here."""

from __future__ import annotations

from calibrated_kabsch.commands import (
    artefacts,
    consistency,
    estimate,
    experiment,
    fit,
    generate,
    list_trials,
    preview,
    run,
    viewer_files,
)

COMMANDS = {
    'list': list_trials,
    'run': run,
    'generate': generate,
    'fit': fit,
    'estimate': estimate,
    'experiment': experiment,
    'viewer-files': viewer_files,
    'preview': preview,
    'consistency': consistency,
    'artefacts': artefacts,
}
