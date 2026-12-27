"""Runs one dataset generation in its own process, so the GUI stays responsive and can stop it.

Stops as soon as its standard input closes: when the user cancels, or if the GUI goes away.
(Killing it from outside isn't enough: in a Windows virtual environment, python.exe is only
a launcher, and killing that leaves the real process running.)

Usage: python worker.py <sweep json> <output file>. Prints one JSON object per line.
"""
import json
import os
import sys
import threading

from frc_shot_sim.simulate import generate_dataset
from frc_shot_sim.sweep import Sweep


def send(**message):
    print(json.dumps(message), flush=True)


def exit_when_input_closes():
    sys.stdin.buffer.read()
    os._exit(2)


if __name__ == '__main__':
    threading.Thread(target=exit_when_input_closes, daemon=True).start()
    sweep = Sweep.from_json(sys.argv[1])
    try:
        found = generate_dataset(sweep, sys.argv[2], lambda done, hits: send(done=done, hits=hits))
    except Exception as error:
        send(error=f'{type(error).__name__}: {error}')
        sys.exit(1)
    send(finished=found)
