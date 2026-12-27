"""Live event fan-out for the local monitoring API."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.client import HTTPConnection

import pytest

from imago.events import (
    Event,
    EventHub,
    SubscriberLimitError,
    encode,
)
from imago.http_api import HttpApiServer
from imago.runtime_status import RuntimeStatus
from imago.jobs import SubmittedJobQueue
from gallery_layout import catalog_for


def _read_event(reader, timeout_lines: int = 200) -> dict:
    """Read one SSE frame from an open stream."""

    fields: dict[str, str] = {}
    data: list[str] = []
    for _ in range(timeout_lines):
        raw = reader.readline()
        if not raw:
            raise AssertionError("event stream closed early")
        line = raw.decode().rstrip("\n")
        if line == "":
            if "event" in fields or data:
                fields["data"] = "\n".join(data)
                return fields
            fields = {}
            data = []
            continue
        if line.startswith(":"):
            fields.setdefault("comment", line[1:].strip())
            continue
        name, _, value = line.partition(":")
        value = value.lstrip()
        if name == "data":
            data.append(value)
        else:
            fields[name] = value
    raise AssertionError("no complete event received")


def test_hub_fans_out_events_to_every_subscriber():
    hub = EventHub()
    with hub.subscribe() as first, hub.subscribe() as second:
        hub.publish("jobs", {"event": "queued"})
        assert [event.type for event in first.drain(1)] == ["jobs"]
        assert [event.data for event in second.drain(1)] == [
            {"event": "queued"}
        ]


def test_hub_coalesces_status_but_preserves_order():
    hub = EventHub()
    with hub.subscribe() as subscriber:
        hub.publish("status", {"stage": "one"})
        hub.publish("jobs", {"event": "queued"})
        hub.publish("status", {"stage": "two"})
        batch = subscriber.drain(1)

    assert [event.type for event in batch] == ["jobs", "status"]
    assert batch[-1].data == {"stage": "two"}
    assert [event.id for event in batch] == sorted(event.id for event in batch)


def test_hub_drops_readers_that_fall_too_far_behind():
    hub = EventHub(max_backlog=4, max_subscribers=1)
    subscriber = hub.subscribe()
    for index in range(6):
        hub.publish("jobs", {"index": index})

    assert subscriber.overflowed is True
    assert subscriber.drain(0) is None
    # The overflowed stream released its slot.
    hub.subscribe().close()


def test_hub_replays_events_missed_while_disconnected():
    hub = EventHub()
    hub.publish("jobs", {"event": "queued"})
    marker = hub.publish("jobs", {"event": "running"})
    hub.publish("jobs", {"event": "succeeded"})

    with hub.subscribe(last_event_id=marker.id) as resumed:
        replayed = resumed.drain(0)
        assert resumed.replay_complete is True

    assert [event.data["event"] for event in replayed] == ["succeeded"]


@pytest.mark.parametrize("cursor", [0, 99])
def test_hub_rejects_incomplete_or_foreign_replay_cursors(cursor):
    hub = EventHub(replay_size=2)
    for index in range(4):
        hub.publish("jobs", {"index": index})

    with hub.subscribe(last_event_id=cursor) as resumed:
        assert resumed.replay_complete is False
        assert resumed.drain(0) == []


def test_hub_rejects_a_cursor_from_an_older_process_epoch():
    previous = EventHub(initial_sequence=1_000)
    cursor = previous.publish("status", {}).id
    restarted = EventHub(initial_sequence=2_000)
    restarted.publish("status", {})

    with restarted.subscribe(last_event_id=cursor) as resumed:
        assert resumed.replay_complete is False
        assert resumed.drain(0) == []


def test_hub_enforces_a_subscriber_ceiling_and_releases_slots():
    hub = EventHub(max_subscribers=1)
    first = hub.subscribe()
    with pytest.raises(SubscriberLimitError):
        hub.subscribe()
    first.close()
    hub.subscribe().close()


def test_hub_close_unblocks_waiting_streams():
    hub = EventHub()
    subscriber = hub.subscribe()
    result: list[object] = []

    def wait() -> None:
        result.append(subscriber.drain(5))

    thread = threading.Thread(target=wait)
    thread.start()
    hub.close()
    thread.join(timeout=5)

    assert result == [None]
    assert hub.publish("status", {}) is None


def test_encode_renders_the_event_stream_wire_format():
    payload = encode(Event(7, "status", {"stage": "sampling"}))
    assert payload == b'id: 7\nevent: status\ndata: {"stage":"sampling"}\n\n'


def test_events_endpoint_streams_runtime_and_job_transitions(tmp_path):
    runtime = RuntimeStatus("service")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with SubmittedJobQueue(tmp_path / "state") as queue:
        with HttpApiServer(
            "127.0.0.1", 0, catalog, runtime, queue
        ) as server:
            host, port = server.address
            connection = HTTPConnection(host, port, timeout=10)
            connection.request("GET", "/v1/events")
            response = connection.getresponse()

            assert response.status == HTTPStatus.OK
            assert response.headers["Content-Type"] == "text/event-stream"
            assert response.headers["Cache-Control"] == "no-store, no-transform"

            hello = _read_event(response)
            assert hello["event"] == "hello"
            greeting = json.loads(hello["data"])
            assert int(hello["id"]) == greeting["last_event_id"]
            assert greeting["status"]["mode"] == "service"
            assert greeting["status"]["instance_id"]
            assert greeting["counts"] == queue.counts()
            assert greeting["resumed"] is False
            assert greeting["replay_complete"] is True

            runtime.ready()
            ready = _read_event(response)
            assert ready["event"] == "status"
            assert json.loads(ready["data"])["state"] == "idle"

            job = queue.submit("a quiet street at dawn")
            queued = _read_event(response)
            assert queued["event"] == "jobs"
            body = json.loads(queued["data"])
            assert body["event"] == "queued"
            assert body["job"]["id"] == job.job_id
            assert body["counts"]["queued"] == 1

            queue.claim_next()
            assert json.loads(_read_event(response)["data"])["event"] == (
                "running"
            )

            output = "workspaces/owner/create/2026-12/a.png"
            queue.complete(job.job_id, [output])
            finished = json.loads(_read_event(response)["data"])
            assert finished["event"] == "succeeded"

            runtime.complete([output])
            events = {
                event["event"]: json.loads(event["data"])
                for event in (_read_event(response), _read_event(response))
            }
            assert set(events) == {"status", "images"}
            assert events["images"]["outputs"] == [output]

            connection.close()


def test_events_endpoint_requires_resync_after_replay_history_is_lost(
    tmp_path,
):
    runtime = RuntimeStatus("service")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        for index in range(130):
            server.events.publish("jobs", {"index": index})
        host, port = server.address
        connection = HTTPConnection(host, port, timeout=5)
        connection.request("GET", "/v1/events?last_event_id=1")
        response = connection.getresponse()
        hello = _read_event(response)
        greeting = json.loads(hello["data"])
        connection.close()

    assert greeting["resumed"] is True
    assert greeting["replay_complete"] is False
    assert int(hello["id"]) == greeting["last_event_id"]


def test_events_endpoint_rejects_a_malformed_cursor(tmp_path):
    runtime = RuntimeStatus("service")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        connection = HTTPConnection(host, port, timeout=5)
        connection.request("GET", "/v1/events?last_event_id=soon")
        response = connection.getresponse()
        body = json.loads(response.read())
        connection.close()

    assert response.status == HTTPStatus.BAD_REQUEST
    assert body["error"]["code"] == "invalid_request"


def test_events_endpoint_refuses_more_streams_than_the_ceiling(tmp_path):
    runtime = RuntimeStatus("service")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with HttpApiServer(
        "127.0.0.1", 0, catalog, runtime, max_event_streams=1
    ) as server:
        host, port = server.address
        first = HTTPConnection(host, port, timeout=5)
        first.request("GET", "/v1/events")
        first_response = first.getresponse()
        assert first_response.status == HTTPStatus.OK

        second = HTTPConnection(host, port, timeout=5)
        second.request("GET", "/v1/events")
        rejected = second.getresponse()

        assert rejected.status == HTTPStatus.SERVICE_UNAVAILABLE
        assert rejected.headers["Content-Type"] == (
            "application/json; charset=utf-8"
        )
        body = json.loads(rejected.read())
        assert body["error"]["code"] == "too_many_streams"
        first.close()
        second.close()


def test_events_include_storage_and_job_resource_scope(tmp_path):
    from imago.workflow_config import WorkflowConfig

    runtime = RuntimeStatus("service")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    config = WorkflowConfig(model_root=str(tmp_path / "models"), loras=[])

    with SubmittedJobQueue(tmp_path / "state") as queue:
        with HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            submitted_jobs=queue,
            job_config=config,
        ) as server:
            host, port = server.address
            connection = HTTPConnection(host, port, timeout=10)
            connection.request("GET", "/v1/events")
            response = connection.getresponse()

            hello = _read_event(response)
            greeting = json.loads(hello["data"])
            assert isinstance(greeting["status"]["storage"], list)
            assert greeting["status"]["storage"]

            # Plain Studio job omits scope; workspace-scoped subdirs carry kind+id.
            plain = queue.submit({"prompt": "plain"}, config)
            ev_plain = json.loads(_read_event(response)["data"])
            assert ev_plain["job"]["id"] == plain.job_id
            assert "scope" not in ev_plain

            comp_id = "a" * 32
            wf_id = "b" * 32
            edit_id = "c" * 32

            comp = queue.submit_many(
                [{"prompt": "cmp", "output": {"subdir": f"compare/{comp_id}"}}],
                config,
                allow_reserved_output=True,
            )[0]
            ev_comp = json.loads(_read_event(response)["data"])
            assert ev_comp["job"]["id"] == comp.job_id
            assert ev_comp["scope"] == {"kind": "comparison", "id": comp_id}

            wf = queue.submit_many(
                [{"prompt": "wf", "output": {"subdir": f"workflows/{wf_id}"}}],
                config,
                allow_reserved_output=True,
            )[0]
            ev_wf = json.loads(_read_event(response)["data"])
            assert ev_wf["job"]["id"] == wf.job_id
            assert ev_wf["scope"] == {"kind": "workflow", "id": wf_id}

            edit = queue.submit_many(
                [{"prompt": "ed", "output": {"subdir": f"edits/{edit_id}"}}],
                config,
                allow_reserved_output=True,
            )[0]
            ev_edit = json.loads(_read_event(response)["data"])
            assert ev_edit["job"]["id"] == edit.job_id
            assert ev_edit["scope"] == {"kind": "edit", "id": edit_id}

            runtime.ready()
            status_ev = json.loads(_read_event(response)["data"])
            assert isinstance(status_ev["storage"], list)
            assert status_ev["storage"]

            connection.close()

