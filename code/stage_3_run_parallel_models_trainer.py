import subprocess
import sys
import time
import os

def launchTask(script):
  #    print "Launching: ", script
  task = subprocess.Popen("PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 " + sys.executable + " " + script, shell=True, executable="/bin/bash")
  return task


# ------------------------- main -----------------------------------------------

spatial_sizes = [5, 9]
# Map each spatial size to a specific batch size to optimize GPU usage
batch_sizes_map = {
    5: 163840,
    9: 81920,
    15: 4096,
    21: 2048,
    31: 1024,
    47: 1024,
    63: 1024,
    81: 1024
}
POLL_INTERVAL = 15.  # seconds between checking status of tasks
MAX_CONCURRENT = 8

scripts = []
for s in spatial_sizes:
  b = batch_sizes_map[s]
  scripts.append(f'code/model_trainer.py --size={s} --batch_size={b}')

# fire off up-to MAX_CONCURRENT subprocesses...
tasks = list()
for i, script in enumerate(scripts):
  if i >= MAX_CONCURRENT:
    break
  tasks.append(launchTask(script))

scripts = scripts[len(tasks):]  # remove those scripts we've just launched...

while len(tasks) > 0:
  finishedList = []
  for task in tasks:
    retCode = task.poll()
    if retCode != None:
      finishedList.append(task)
      # more scripts to be run?
      if len(scripts) > 0:
        tasks.append(launchTask(scripts[0]))
        del scripts[0]
  for task in finishedList:
    tasks.remove(task)

  time.sleep(POLL_INTERVAL)

print("run_parallel_models.py: Done!:")
