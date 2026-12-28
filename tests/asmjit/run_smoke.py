#!/usr/bin/env python3
"""Run self-checking firmware through the interpreter and AsmJit."""
import argparse
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("simulator")
parser.add_argument("firmware")
parser.add_argument("isa")
args = parser.parse_args()
for backend in ("interp", "asmjit"):
    for mode in ("plain", "disassembly", "plugin"):
        command = [args.simulator, "-f", args.firmware, "--isa", args.isa,
                   "--backend", backend, "--ilimit", "10000"]
        if mode == "disassembly":
            command.append("--disass")
        if mode == "plugin":
            config = Path(__file__).resolve().parents[2] / "contrib" / "instr" / (args.isa.split("_")[0].upper() + "_instr.yaml")
            command.extend(["--plugin", f"ic={config}"])
        run = subprocess.run(command, capture_output=True, text=True, timeout=30)
        output = run.stdout + run.stderr
        if run.returncode != 0 or "ASMJIT-SMOKE-PASS" not in output:
            raise SystemExit(f"Failed: {command}\n{output}")
        print(f"PASS {args.isa} {backend} mode={mode}")
