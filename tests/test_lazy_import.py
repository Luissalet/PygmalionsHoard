"""Opening the app must not pay for a library that only some screens need."""
import subprocess
import sys


def test_the_heavy_library_waits_until_it_is_used():
    code = """
import sys, threading
import galton_hoard.checkers.mathcheck
assert not {"sympy"} & set(sys.modules), "read on import"
broken = []
def use():
    try:
        from galton_hoard.checkers import mathcheck
        mathcheck._read_sympy()
    except Exception as error:
        broken.append(error)
threads = [threading.Thread(target=use) for _ in range(6)]
[t.start() for t in threads]; [t.join() for t in threads]
assert not broken, broken
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
