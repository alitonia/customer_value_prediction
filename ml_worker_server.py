"""Standalone ML worker process.

Runs as a fresh `python ml_worker_server.py` subprocess (NOT a fork/spawn of the
Streamlit process). Reads pickled requests from stdin, writes pickled responses to
stdout. A native crash here cannot take down the Streamlit server.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle

import ml_worker


def main():
    inp = sys.stdin.buffer
    out = sys.stdout.buffer
    while True:
        try:
            req = pickle.load(inp)
        except EOFError:
            break
        fn = getattr(ml_worker, req["fn"])
        try:
            arg = req.get("arg")
            result = fn(arg) if arg is not None else fn()
            resp = {"ok": True, "result": result}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        pickle.dump(resp, out)
        out.flush()


if __name__ == "__main__":
    main()
