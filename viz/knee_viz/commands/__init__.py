"""The commands of python -m knee_viz, one file each: HELP, add_arguments(parser) and run(args). The module docstring is
the command's help text. Only these files print."""

from knee_viz.commands import artefacts, consistency, dashboard, learning, placement, preview, report

COMMANDS = {
    'report': report,
    'dashboard': dashboard,
    'learning': learning,
    'preview': preview,
    'consistency': consistency,
    'artefacts': artefacts,
    'placement': placement,
}
