#!/usr/bin/env python3
"""Guard: the server must never spawn a shell or use fork() to run a child process.

* popen()/system() pass a request-derived string through /bin/sh (shell injection).
* fork() fails with ENOMEM inside nefon-serve once the engine has cudaHostRegister'ed
  its populated hugepage arenas (reproduced on RTX 3090 + CUDA 13.4: every image/video
  request died with "fork() failed"). posix_spawn (CLONE_VM|CLONE_VFORK) is fine.

usage: test_no_fork_or_shell.py <dir>...     Exit code: 0 = clean, 1 = violation found.
"""
import re
import sys
from pathlib import Path

BANNED = re.compile(r"\b(popen|pclose|system|fork|vfork|execl|execle|execlp|execv|execvp|execvpe)\s*\(")


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def main(dirs):
    bad = []
    for d in dirs:
        for p in sorted(Path(d).rglob("*")):
            if p.suffix not in (".cpp", ".hpp", ".cu", ".cuh", ".c", ".h", ".cc"):
                continue
            text = strip_comments(p.read_text(errors="replace"))
            for i, line in enumerate(text.splitlines(), 1):
                for m in BANNED.finditer(line):
                    bad.append(f"{p}:{i}: {line.strip()[:140]}")
    if bad:
        print("BANNED process-spawning call(s) found (use posix_spawn via ExecPipe):")
        for b in bad:
            print("  " + b)
        return 1
    print("no popen/system/fork/exec* calls in", ", ".join(dirs))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
