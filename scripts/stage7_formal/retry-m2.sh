#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd "$suite"
export STAGE8_PAGEABLE_BACKUP=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec 7>>"$suite/m2-retry.lock"
flock -n 7 || { echo "M2 retry already running"; exit 1; }
exec 6>>"$STAGE7_WORK/parallel-four-v1/parallel.lock"
flock -n 6 || { echo "Original launcher still active"; exit 1; }
sha256sum -c parallel-ready.sha256
python - <<'PY'
import torch
from formal_hook import install_pageable_backup
from vllm.device_allocator.cumem import CuMemAllocator
install_pageable_backup()
torch.cuda.set_device(0)
expected = torch.arange(262144, dtype=torch.int32)
allocator = CuMemAllocator.get_instance()
with allocator.use_memory_pool(tag="weights"):
    value = expected.cuda()
torch.cuda.synchronize()
allocator.sleep(("weights",))
backups = [d.cpu_backup_tensor for d in allocator.pointer_to_data.values() if d.tag == "weights"]
assert backups and all(t is not None and not t.is_pinned() for t in backups)
allocator.wake_up(["weights"])
torch.cuda.synchronize()
assert torch.equal(value.cpu(), expected)
print("M2_GPU_BACKUP_ROUNDTRIP_OK", flush=True)
PY
exec bash "$suite/parallel.sh" M2 --tokens 450000
