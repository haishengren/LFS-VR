"""Run every reproduction script in sequence and report the exit status of each.

    python src/run_all.py

The leave-one-fuel-out sweep over 39 fuels dominates the runtime (about 42 min on
a laptop); the other four scripts take about 8 min together.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ['train_main_model.py', 'mismatch_descriptor_test.py', 'family_leave_out.py',
         'rp3_validation.py', 'lofo_leave_one_fuel_out.py']

failed = []
t_start = time.time()
for step in STEPS:
    print('=' * 24, step, flush=True)
    t0 = time.time()
    proc = subprocess.run([sys.executable, os.path.join(HERE, step)], cwd=HERE)
    print('[%s] exit=%d  (%.1f s)' % (step, proc.returncode, time.time() - t0), flush=True)
    if proc.returncode != 0:
        failed.append(step)

print('=' * 24)
print('total %.1f s' % (time.time() - t_start))
if failed:
    print('FAILED:', ', '.join(failed))
    sys.exit(1)
print('all %d scripts finished with exit status 0' % len(STEPS))
