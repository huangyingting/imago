"""Containment email notification tests."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

from notifications import ContainmentNotifier, NotificationError, build_local_notifier


VM = {
    "name": "vm-one",
    "subscription_id": "subscription-one",
    "resource_group": "rg-one",
    "vm_name": "azure-vm-one",
}


class FakeState:
    def __init__(self, data):
        self.data = data

    def bind_vm_key(self, _legacy, _stable):
        return self.data

    def get_vm_state(self, _name):
        return dict(self.data)


class ContainmentNotifierTests(unittest.TestCase):
    def notifier(self, email_client=None):
        return ContainmentNotifier(
            account_url="https://storage.example.test",
            container_name="state",
            prefix="notifications",
            credential=Mock(),
            email_endpoint="https://email.example.test",
            sender="DoNotReply@example.azurecomm.net",
            recipients=["ythuang@microsoft.com"],
            email_client=email_client or Mock(),
        )

    def test_active_lockout_is_claimed_and_sent_once(self):
        email_client = Mock()
        email_client.begin_send.return_value.result.return_value = {
            "id": "operation-one",
            "status": "Succeeded",
        }
        marker = Mock()
        marker.upload_blob.side_effect = [None, None, ResourceExistsError()]
        notifier = self.notifier(email_client)
        state = FakeState(
            {
                "recovery_lockout": True,
                "recovery_lockout_reason": "service failed twice",
                "permanently_disabled": False,
            }
        )

        with patch.object(notifier, "_marker", return_value=marker):
            notifier.reconcile({"vms": [VM]}, state)
            notifier.reconcile({"vms": [VM]}, state)

        email_client.begin_send.assert_called_once()
        message = email_client.begin_send.call_args.args[0]
        send_options = email_client.begin_send.call_args.kwargs
        self.assertEqual(
            message["recipients"]["to"][0]["address"],
            "ythuang@microsoft.com",
        )
        self.assertIn("service failed twice", message["content"]["plainText"])
        self.assertFalse(send_options["polling"])
        self.assertEqual(send_options["connection_timeout"], 10)
        self.assertEqual(send_options["read_timeout"], 20)
        email_client.begin_send.return_value.result.assert_not_called()

    def test_cleared_incident_removes_marker_to_rearm_alerting(self):
        marker = Mock()
        notifier = self.notifier()
        state = FakeState(
            {"recovery_lockout": False, "permanently_disabled": False}
        )

        with patch.object(notifier, "_marker", return_value=marker):
            notifier.reconcile({"vms": [VM]}, state)

        self.assertEqual(marker.delete_blob.call_count, 2)

    def test_missing_clear_marker_is_not_an_error(self):
        marker = Mock()
        marker.delete_blob.side_effect = ResourceNotFoundError()
        notifier = self.notifier()

        with patch.object(notifier, "_marker", return_value=marker):
            notifier.reconcile(
                {"vms": [VM]},
                FakeState(
                    {"recovery_lockout": False, "permanently_disabled": False}
                ),
            )

    def test_email_failure_keeps_claim_and_surfaces_notification_error(self):
        email_client = Mock()
        email_client.begin_send.side_effect = NotificationError("send failed")
        marker = Mock()
        notifier = self.notifier(email_client)

        with patch.object(notifier, "_marker", return_value=marker):
            with self.assertRaises(NotificationError):
                notifier.reconcile(
                    {"vms": [VM]},
                    FakeState(
                        {
                            "recovery_lockout": True,
                            "recovery_lockout_reason": "failed",
                            "permanently_disabled": False,
                        }
                    ),
                )

        marker.delete_blob.assert_not_called()

    def test_local_markers_are_private_and_rearm_after_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "markers"
            email = Mock()
            notifier = ContainmentNotifier(marker_directory=str(path), email_endpoint="https://email.example",
                                            sender="sender@example.com", recipients=["recipient@example.com"],
                                            email_client=email)
            state = FakeState({"recovery_lockout": True, "permanently_disabled": False})
            notifier.reconcile({"vms": [VM]}, state)
            notifier.reconcile({"vms": [VM]}, state)
            self.assertEqual(email.begin_send.call_count, 1)
            self.assertEqual(next(path.glob("*.json")).stat().st_mode & 0o777, 0o600)
            notifier.reconcile({"vms": [VM]}, FakeState({"recovery_lockout": False}))
            self.assertEqual(list(path.glob("*.json")), [])
            notifier.reconcile({"vms": [VM]}, state)
            self.assertEqual(email.begin_send.call_count, 2)

    def test_local_notifier_is_optional(self):
        self.assertIsNone(build_local_notifier({"global": {}}))


if __name__ == "__main__":
    unittest.main()
