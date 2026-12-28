"""Disable transparent huge pages for this process tree (inherited across fork/exec), then exec the command."""
import ctypes, os, sys
ctypes.CDLL("libc.so.6", use_errno=True).prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE
os.execvp(sys.argv[1], sys.argv[1:])
