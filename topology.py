"""Eight paired seeds per host, independently of the number of hosts."""
import os

NODES = int(os.environ.get('JOINT_NODES', '9'))
if NODES not in (8, 9):
    raise ValueError('JOINT_NODES must be 8 or 9')
GPUS = 8
WORLD = GPUS * NODES
