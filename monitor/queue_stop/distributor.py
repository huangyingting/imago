"""Serialize the scheduled distributor with queue-empty shutdowns."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

from coordination import (
    ASSIGNMENTS_PATH,
    atomic_json,
    load_assignments,
    load_state,
    shared_lock,
)

SCRIPT = Path("/home/azureuser/t2i-next/scripts/distribute-uncommitted-prompts.py")


def main() -> int:
    with shared_lock():
        state = load_state()
        blocked = set(state["records"])
        spec = importlib.util.spec_from_file_location("t2i_prompt_distributor", SCRIPT)
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot load prompt distributor")
        distributor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(distributor)
        original_eligible = distributor.eligible_targets
        original_distribute = distributor.distribute_one

        def eligible(args):
            args.targets = [
                name for name in args.targets if name.upper() not in blocked
            ]
            return original_eligible(args)

        def distribute(args, repo, target, source):
            # Record before copying: even a failed transfer can have published a file.
            assignments = load_assignments()
            assignments[target.upper()] = time.time()
            atomic_json(ASSIGNMENTS_PATH, assignments, mode=0o600)
            return original_distribute(args, repo, target, source)

        distributor.eligible_targets = eligible
        distributor.distribute_one = distribute
        try:
            return distributor.main()
        except (
            distributor.DistributionError,
            distributor.subprocess.CalledProcessError,
        ) as error:
            print(f"prompt distribution failed: {error}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
