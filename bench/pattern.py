"""Extract a pattern from historical shell text; never execute commands or expand variables."""

import re
import shlex

_VALUE = {"--after-context", "--before-context", "--context", "--max-count", "--include",
          "--exclude", "--exclude-dir", "--exclude-from", "--binary-files", "--directories",
          "--devices", "--label"}
_STOP = {"|", "||", "&&", ";", "&", ">", ">>", "<", "(", ")"}


def grep_pattern(cmd):
    # A historical row can have a leading cd, pipes or redirects. Only use the first grep.
    match = re.search(r"(?:^|[\s;|&(])(?:[\w./-]*/)?grep\s+", cmd[:32000])
    if not match:
        return ""
    lexer = shlex.shlex(cmd[match.end():32000], posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        for word in lexer:
            if word in _STOP:
                return ""
            if word == "--":
                return next(lexer)
            if not word.startswith("-") or word == "-":
                return word
            if word.startswith("--"):
                name, eq, value = word.partition("=")
                if name == "--regexp":
                    return value if eq else next(lexer)
                if name == "--file":
                    return ""  # never read a pattern file
                if name in _VALUE and not eq:
                    next(lexer)
                continue
            # Handle short bundles, attached/separate counts and -ePATTERN, including -e -x.
            option = re.search(r"[ABCmefDd]", word[1:])
            if option:
                flag = option.group()
                if flag == "f":
                    return ""
                arg = word[option.end() + 1:] or next(lexer)
                if flag == "e":
                    return arg
    except (StopIteration, ValueError):
        pass
    return ""
