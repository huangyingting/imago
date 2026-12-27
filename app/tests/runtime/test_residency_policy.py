"""Which resident components leave the GPU when an admission needs room."""

from __future__ import annotations

import threading

from imago.residency import ComponentKey, MemoryReservation, ResidencyManager


def resident(manager: ResidencyManager, owner: str, role: str, size: int, released: list[str]) -> None:
    key = ComponentKey(owner, role, f"{owner}-{role}")
    manager.register(key, lambda: released.append(f"{owner}:{role}"), lambda: size)


def admit(manager: ResidencyManager, size: int) -> None:
    manager.activate("incoming", MemoryReservation("incoming", "work", size, 0, keep_foreign=True))


def test_the_smallest_component_that_covers_the_shortfall_goes_alone():
    manager, released = ResidencyManager(budget_bytes=100), []
    for owner, size in (("a", 50), ("b", 22), ("c", 8)):
        resident(manager, owner, "dit", size, released)
    admit(manager, 40)  # 80 resident + 40 incoming: 20 short
    assert released == ["b:dit"]


def test_without_a_covering_component_the_largest_goes_first():
    manager, released = ResidencyManager(budget_bytes=100), []
    for owner, size in (("b", 25), ("c", 20), ("d", 10)):
        resident(manager, owner, "dit", size, released)
    admit(manager, 90)  # 55 resident + 90 incoming: 45 short
    # 25 goes first, then the smallest that covers the remaining 20.
    assert released == ["b:dit", "c:dit"]


def test_what_this_job_and_the_next_need_stays_longest():
    manager, released = ResidencyManager(budget_bytes=100), []
    resident(manager, "current", "dit", 30, released)
    resident(manager, "next", "dit", 30, released)
    resident(manager, "idle", "dit", 30, released)
    manager.plan_job({"current"})
    manager.plan_next_job({"next"})
    admit(manager, 40)
    assert released == ["idle:dit"]
    admit(manager, 70)
    assert released == ["idle:dit", "next:dit"]


def test_unneeded_text_encoders_stay_warm_after_unneeded_transformers():
    manager, released = ResidencyManager(budget_bytes=100), []
    resident(manager, "idle", "text_encoder", 10, released)
    resident(manager, "idle", "dit", 30, released)
    manager.plan_job({"current"})
    manager.plan_next_job(set())
    admit(manager, 75)
    assert released == ["idle:dit"]


def test_a_finished_stage_needs_its_models_only_as_much_as_the_next_job_does():
    """After the render, a finishing stage may move the render model, since
    only the next job (assumed alike) still needs it, ahead of models the
    remaining stages use."""
    manager, released = ResidencyManager(budget_bytes=100), []
    resident(manager, "render", "dit", 40, released)
    resident(manager, "finish:upscaler", "upscaler", 40, released)
    manager.plan_job({"render", "finish:upscaler", "finish:seedvr2"})
    manager.advance_job({"finish:upscaler", "finish:seedvr2"})
    manager.activate(
        "finish:seedvr2",
        MemoryReservation("finish:seedvr2", "seedvr2", 30, 0, keep_foreign=True),
        make_active=False,
    )
    assert released == ["render:dit"]
    manager.end_job()


def test_a_shared_component_stays_while_any_of_its_users_is_needed():
    manager, released = ResidencyManager(budget_bytes=100), []
    key = ComponentKey("shared-loader", "text_encoder", "encoder")
    manager.register(key, lambda: released.append("shared"), lambda: 40, lambda: frozenset({"a", "b"}))
    resident(manager, "idle", "dit", 40, released)
    manager.plan_job({"b"})
    admit(manager, 60)  # 20 short
    assert released == ["idle:dit"]


def test_admission_measures_residents_outside_its_lock():
    """Measuring takes the component cache's lock, whose holders touch the
    residency; measuring under the residency lock would deadlock them."""
    manager, released = ResidencyManager(budget_bytes=100), []
    key = ComponentKey("idle", "dit", "idle-dit")
    touched: list[bool] = []

    def measure() -> int:
        # Another thread (a cache hit) touches the resident meanwhile.
        other = threading.Thread(target=manager.touch, args=(key,))
        other.start()
        other.join(timeout=2)
        touched.append(not other.is_alive())
        return 30

    manager.register(key, lambda: released.append("idle:dit"), measure)
    admit(manager, 40)
    assert touched and all(touched)
    assert released == []


def test_the_active_backend_is_read_without_measuring():
    manager, measured = ResidencyManager(budget_bytes=100), []
    manager.register(ComponentKey("a", "dit", "a-dit"), lambda: None, lambda: measured.append(1) or 10)
    assert manager.active_backend() is None
    manager.activate("a")
    measured.clear()
    assert manager.active_backend() == "a"
    assert measured == []
