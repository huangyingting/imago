"""Regression checks for the Azure worker RAID contract."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
PLAYBOOK = (ROOT / "ansible" / "worker.yml").read_text()
INVENTORY = (ROOT / "ansible" / "inventory.example.yml").read_text()
RAID_TASKS = (ROOT / "ansible" / "tasks" / "raid.yml").read_text()
BICEP = (ROOT / "infra" / "main.bicep").read_text()
DEPLOY = (ROOT / "infra" / "deploy.ps1").read_text()


class RaidContractTests(unittest.TestCase):
    def test_worker_imports_raid_tasks_for_four_luns(self):
        self.assertIn("ansible.builtin.import_tasks: tasks/raid.yml", PLAYBOOK)
        self.assertIn("raid_device: /dev/md/krea2-data", PLAYBOOK)
        for lun in range(4):
            self.assertIn(f"      - {lun}", PLAYBOOK)
        self.assertIn("ansible.builtin.wait_for_connection", PLAYBOOK)

    def test_bicep_uses_scsi_and_four_independent_disks(self):
        self.assertIn("diskControllerType: 'SCSI'", BICEP)
        self.assertIn("var dataDiskCount = 4", BICEP)
        self.assertIn("param dataDiskSizeGB int = 128", BICEP)
        self.assertIn("deleteOption: 'Detach'", BICEP)

    def test_regular_priority_and_small_disks_can_be_overridden(self):
        self.assertIn("param vmPriority string = 'Spot'", BICEP)
        self.assertIn("vmPriority == 'Spot'", BICEP)
        self.assertIn("priority: vmPriority", BICEP)
        self.assertIn("[string]$VmPriority = 'Spot'", DEPLOY)
        self.assertIn("[int]$DataDiskSizeGB = 128", DEPLOY)
        self.assertIn('"vmPriority=$VmPriority"', DEPLOY)
        self.assertIn('"dataDiskSizeGB=$DataDiskSizeGB"', DEPLOY)

    def test_standard_security_type_is_applied_only_at_vm_creation(self):
        self.assertIn("param applyStandardSecurityType bool = true", BICEP)
        self.assertIn("securityProfile: applyStandardSecurityType ?", BICEP)
        self.assertIn("function Test-AzureVmExists", DEPLOY)
        self.assertIn("applyStandardSecurityType=$(", DEPLOY)

    def test_deployment_accepts_rfc4716_public_keys(self):
        self.assertIn("BEGIN SSH2 PUBLIC KEY", DEPLOY)
        self.assertIn("-i -m RFC4716", DEPLOY)

    def test_ssh_uses_port_22222_at_guest_subnet_and_nic(self):
        self.assertIn("var sshPort = 22222", BICEP)
        self.assertIn("resource subnetNetworkSecurityGroup", BICEP)
        self.assertIn("resource nicNetworkSecurityGroup", BICEP)
        self.assertEqual(BICEP.count("securityRules: sshSecurityRules"), 2)
        self.assertIn("id: subnetNetworkSecurityGroup.id", BICEP)
        self.assertIn("id: nicNetworkSecurityGroup.id", BICEP)
        self.assertIn("destinationPortRange: string(sshPort)", BICEP)
        self.assertNotIn("destinationPortRange: '22'", BICEP)
        self.assertIn("name: 'configure-ssh-port'", BICEP)
        self.assertIn("'__SSH_PORT__', string(sshPort)", BICEP)
        self.assertIn("Port __SSH_PORT__", BICEP)
        self.assertIn("install -d -m 0755 /run/sshd", BICEP)
        self.assertIn("systemctl disable --now ssh.socket", BICEP)
        self.assertIn("systemctl restart ssh.service", BICEP)
        self.assertIn("sport = :__SSH_PORT__", BICEP)
        self.assertIn("sport = :22", BICEP)
        self.assertIn("ansible_port: 22222", INVENTORY)
        self.assertIn("ansible_port = $sshPort", DEPLOY)

    def test_creation_requires_opt_in_and_pristine_disks(self):
        self.assertIn("raid_allow_create: true", INVENTORY)
        self.assertIn("raid_allow_create | default(false) | bool", RAID_TASKS)
        self.assertIn("/dev/disk/azure/scsi1/lun{{ item }}", RAID_TASKS)
        self.assertIn("wipefs -n --noheadings", RAID_TASKS)
        self.assertIn("unknown disk signature", RAID_TASKS)
        self.assertIn("partitions or child devices", RAID_TASKS)
        self.assertIn("another device holds it", RAID_TASKS)
        self.assertNotIn("--force", RAID_TASKS)
        self.assertNotIn("wipefs -a", RAID_TASKS)

    def test_array_and_mount_are_persistent(self):
        self.assertIn("mdadm --detail --export", RAID_TASKS)
        self.assertIn("/etc/mdadm/mdadm.conf", RAID_TASKS)
        self.assertIn("notify: Refresh initramfs", RAID_TASKS)
        self.assertIn("- update-initramfs", PLAYBOOK)
        self.assertIn("/etc/fstab", RAID_TASKS)
        self.assertIn("UUID={{ raid_filesystem_uuid.stdout }}", RAID_TASKS)
        self.assertIn("defaults,nofail", RAID_TASKS)
        self.assertIn("name: data.mount", RAID_TASKS)

    def test_deployment_runs_raid_automation_after_azure(self):
        self.assertIn("[switch]$SkipRaidConfiguration", DEPLOY)
        self.assertIn("$outputs.publicIpAddress.value", DEPLOY)
        self.assertIn("raid_allow_create = $true", DEPLOY)
        self.assertIn("$script:Wsl.Source chmod 0600", DEPLOY)
        self.assertIn("$script:Wsl.Source rm -rf", DEPLOY)
        self.assertIn("command -v ansible-playbook", DEPLOY)
        self.assertIn("command -v uvx", DEPLOY)
        self.assertIn("& $script:Wsl.Source $script:AnsibleExecutable", DEPLOY)
        self.assertLess(
            DEPLOY.index("'deployment', 'group', 'create'"),
            DEPLOY.index("& $script:Wsl.Source $script:AnsibleExecutable"),
        )


if __name__ == "__main__":
    unittest.main()
