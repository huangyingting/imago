# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
# //
# // Unless required by applicable law or agreed to in writing, software
# // distributed under the License is distributed on an "AS IS" BASIS,
# // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# // See the License for the specific language governing permissions and
# // limitations under the License.

import torch

from imago.limits import MAX_SEEDVR2_SEED


def seeded_generator(seed: int, device: torch.device) -> torch.Generator:
    """A generator on ``device`` at ``seed``'s start. SeedVR2 draws its
    noise from it rather than reseeding the process-wide generators, which
    other code shares; it yields the stream ``torch.manual_seed`` would."""
    if not 0 <= seed <= MAX_SEEDVR2_SEED:
        raise ValueError(f"SeedVR2 seed must be between 0 and {MAX_SEEDVR2_SEED}")
    return torch.Generator(device).manual_seed(seed)
