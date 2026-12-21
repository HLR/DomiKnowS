"""Optional EAI generation constraints shared by standalone and joint CLIs."""

import argparse


class _MinimumCount(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        token, _, raw = values.rpartition("=")
        if not token or not raw.isdecimal() or int(raw) < 1:
            raise argparse.ArgumentError(self, "expected TOKEN=COUNT with a positive integer count")
        counts = dict(getattr(namespace, self.dest, None) or {})
        if token in counts:
            raise argparse.ArgumentError(self, f"duplicate minimum for {token!r}")
        counts[token] = int(raw)
        setattr(namespace, self.dest, counts)


def add_token_count_arguments(parser, *, joint=False):
    prefix = "--eai-" if joint else "--"
    parser.add_argument(prefix + "require-token", dest="eai_required_tokens", action=_MinimumCount,
                        metavar="TOKEN=COUNT", help="Require a minimum EAI token count. Repeat for different tokens.")
    parser.add_argument(prefix + "forbid-token", dest="eai_forbidden_tokens", action="append",
                        metavar="TOKEN", help="Forbid an EAI token. Repeat for different tokens.")
