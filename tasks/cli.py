"""Read current evaluator arguments and replay saved Table 1 commands."""

import sys

# Earlier command.json files used task-specific names for the same method.
_FATE_ALIASES = {
    "classification": {"consistency"},
    "segmentation": {"consistency", "eata-c"},
    "depth": {"kl", "soft_kl"},
    "detection": {"soft_kl", "consistency"},
}


def parse_tta_args(parser, task, argv=None):
    """Normalize method names at the CLI boundary. Loss names keep their meaning."""
    args = list(sys.argv[1:] if argv is None else argv)
    for i, token in enumerate(args):
        flag, sep, value = token.partition("=")
        if flag == "--method":
            if sep and value in _FATE_ALIASES[task]:
                args[i] = "--method=fate"
            elif not sep and i + 1 < len(args) and args[i + 1] in _FATE_ALIASES[task]:
                args[i + 1] = "fate"
        elif flag.startswith("--consistency-"):
            args[i] = token.replace("--consistency-", "--fate-", 1)
        elif flag == "--consistency_lr":
            args[i] = "--fate-lr" + sep + value
        elif flag == "--kl-independent-drop-path" and task == "depth":
            args[i] = "--fate-independent-drop-path" + sep + value
    return parser.parse_args(args)
