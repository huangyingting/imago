"""Regression checks for the Azure worker RAID contract."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
PLAYBOOK = (ROOT / "ansible" / "worker.yml").read_text()
INVENTORY = (ROOT / "ansible" / "inventory.example.yml").read_text()
RAID_TASKS = (ROOT / "ansible" / "tasks" / "raid.yml").read_text()
SYSTEM_TASKS = (ROOT / "ansible" / "tasks" / "system.yml").read_text()
NVIDIA_TASKS = (ROOT / "ansible" / "tasks" / "nvidia.yml").read_text()
DEVELOPER_TASKS = (
    ROOT / "ansible" / "tasks" / "developer-tools.yml"
).read_text()
COMFYUI_TASKS = (ROOT / "ansible" / "tasks" / "comfyui.yml").read_text()
MODEL_TASKS = (ROOT / "ansible" / "tasks" / "models.yml").read_text()
MODEL_DOWNLOAD_TASKS = (
    ROOT / "ansible" / "tasks" / "download-model.yml"
).read_text()
MODEL_MANIFEST = (ROOT / "models.yml").read_text()
BICEP = (ROOT / "infra" / "main.bicep").read_text()
DEPLOY = (ROOT / "infra" / "deploy.ps1").read_text()


class RaidContractTests(unittest.TestCase):
    def test_worker_imports_raid_tasks_for_four_luns(self):
        self.assertIn("ansible.builtin.import_tasks: tasks/raid.yml", PLAYBOOK)
        self.assertIn("force_handlers: true", PLAYBOOK)
        self.assertIn("raid_device: /dev/md/krea2-data", PLAYBOOK)
        for lun in range(4):
            self.assertIn(f"      - {lun}", PLAYBOOK)
        self.assertIn("ansible.builtin.wait_for_connection", PLAYBOOK)

    def test_bicep_uses_scsi_and_four_independent_disks(self):
        self.assertIn("diskControllerType: 'SCSI'", BICEP)
        self.assertIn("var dataDiskCount = 4", BICEP)
        self.assertIn("param dataDiskSizeGB int = 128", BICEP)
        self.assertIn(
            "param dataDiskStorageAccountType string = 'Standard_LRS'", BICEP
        )
        self.assertIn("name: dataDiskStorageAccountType", BICEP)
        self.assertIn("deleteOption: 'Detach'", BICEP)

    def test_regular_priority_and_small_disks_can_be_overridden(self):
        self.assertIn("param vmPriority string = 'Spot'", BICEP)
        self.assertIn("vmPriority == 'Spot'", BICEP)
        self.assertIn("priority: vmPriority", BICEP)
        self.assertIn("[string]$VmPriority = 'Spot'", DEPLOY)
        self.assertIn("[int]$DataDiskSizeGB = 128", DEPLOY)
        self.assertIn(
            "[string]$DataDiskStorageAccountType = 'Standard_LRS'", DEPLOY
        )
        self.assertIn('"vmPriority=$VmPriority"', DEPLOY)
        self.assertIn('"dataDiskSizeGB=$DataDiskSizeGB"', DEPLOY)
        self.assertIn(
            '"dataDiskStorageAccountType=$DataDiskStorageAccountType"', DEPLOY
        )

    def test_standard_security_type_is_applied_only_at_vm_creation(self):
        self.assertIn("param applyStandardSecurityType bool = true", BICEP)
        self.assertIn("securityProfile: applyStandardSecurityType ?", BICEP)
        self.assertIn("function Test-AzureVmExists", DEPLOY)
        self.assertIn("applyStandardSecurityType=$(", DEPLOY)

    def test_cloud_init_is_applied_only_at_vm_creation_without_extensions(self):
        self.assertIn("param applyBootstrapCustomData bool = true", BICEP)
        self.assertIn("customData: base64(configureSshCloudInit)", BICEP)
        self.assertIn("applyBootstrapCustomData ?", BICEP)
        self.assertIn("applyBootstrapCustomData=$(", DEPLOY)
        self.assertNotIn("virtualMachines/extensions", BICEP)
        self.assertNotIn("Microsoft.Azure.Extensions", BICEP)
        self.assertNotIn("CustomScript", BICEP)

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
        self.assertIn("#cloud-config", BICEP)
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
        self.assertIn("[Alias('SkipRaidConfiguration')]", DEPLOY)
        self.assertIn("[switch]$SkipGuestConfiguration", DEPLOY)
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

    def test_playbook_orders_raid_before_comfyui(self):
        imports = [
            "tasks/system.yml",
            "tasks/nvidia.yml",
            "tasks/raid.yml",
            "tasks/developer-tools.yml",
            "tasks/comfyui.yml",
            "tasks/models.yml",
        ]
        for task_file in imports:
            self.assertIn(f"ansible.builtin.import_tasks: {task_file}", PLAYBOOK)
        self.assertLess(
            PLAYBOOK.index("tasks/raid.yml"),
            PLAYBOOK.index("tasks/comfyui.yml"),
        )
        self.assertLess(
            PLAYBOOK.index("tasks/comfyui.yml"),
            PLAYBOOK.index("tasks/models.yml"),
        )

    def test_system_dependencies_include_requested_build_tools(self):
        self.assertIn("build-essential", SYSTEM_TASKS)
        self.assertIn("python3-dev", SYSTEM_TASKS)
        self.assertIn("linux-headers-{{ ansible_kernel }}", SYSTEM_TASKS)

    def test_nvidia_uses_the_cuda_repository_without_an_extension(self):
        self.assertIn("cuda-keyring_1.1-1_all.deb", PLAYBOOK)
        self.assertIn("- '10de:'", NVIDIA_TASKS)
        self.assertIn("name: cuda", NVIDIA_TASKS)
        self.assertIn("nvidia-smi", NVIDIA_TASKS)
        self.assertIn("ansible.builtin.reboot", NVIDIA_TASKS)
        self.assertIn("nvidia_manage_reboot | default(true) | bool", NVIDIA_TASKS)
        self.assertIn("ansible.builtin.meta: end_play", NVIDIA_TASKS)

    def test_node_24_and_copilot_cli_are_installed_for_admin(self):
        self.assertIn("nvm_version: v0.40.6", PLAYBOOK)
        self.assertIn("node_major_version: '24'", PLAYBOOK)
        self.assertIn("nvm install", DEVELOPER_TASKS)
        self.assertIn("nvm version {{ node_major_version | quote }} || true", DEVELOPER_TASKS)
        self.assertIn("npm install -g @github/copilot", DEVELOPER_TASKS)
        self.assertIn("become_user: \"{{ worker_admin_user }}\"", DEVELOPER_TASKS)

    def test_comfyui_is_pinned_under_data_with_cuda_pytorch(self):
        self.assertIn("comfyui_version: v0.32.0", PLAYBOOK)
        self.assertIn("comfyui_path: /data/ComfyUI", PLAYBOOK)
        self.assertIn("Comfy-Org/ComfyUI.git", PLAYBOOK)
        self.assertIn("https://download.pytorch.org/whl/cu130", COMFYUI_TASKS)
        self.assertIn("torch.cuda.is_available()", COMFYUI_TASKS)

    def test_model_manifest_pins_requested_assets_and_integrity(self):
        requested_destinations = (
            "diffusion_models/moodyKrea2Mix_v50BF16.safetensors",
            "diffusion_models/krea2_turbo_bf16.safetensors",
            "vae/qwen_image_vae.safetensors",
            "text_encoders/qwen3vl_4b_bf16.safetensors",
            "text_encoders/qwen3VL4BAbliteratedComfyui_v10.safetensors",
            "SEEDVR2/seedvr2_ema_7b_fp16.safetensors",
            "SEEDVR2/seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors",
            "SEEDVR2/ema_vae_fp16.safetensors",
            "upscale_models/4xNomosWebPhoto_RealPLKSR.pth",
            "upscale_models/1xSkinContrast-High-SuperUltraCompact.pth",
            "upscale_models/4x-ClearRealityV1.pth",
        )
        for destination in requested_destinations:
            self.assertIn(f"destination: {destination}", MODEL_MANIFEST)
        self.assertIn("models/3152227?fileId=3032933", MODEL_MANIFEST)
        self.assertEqual(MODEL_MANIFEST.count("    sha256: "), 11)
        self.assertEqual(MODEL_MANIFEST.count("    size_bytes: "), 11)
        self.assertNotIn("/resolve/main/", MODEL_MANIFEST)
        self.assertNotIn("token=", MODEL_MANIFEST.lower())

    def test_model_downloads_are_resumable_verified_and_atomic(self):
        self.assertIn("ansible.builtin.include_tasks: download-model.yml", MODEL_TASKS)
        self.assertIn(".part", MODEL_DOWNLOAD_TASKS)
        self.assertIn("--continue-at -", MODEL_DOWNLOAD_TASKS)
        self.assertIn("checksum_algorithm: sha256", MODEL_DOWNLOAD_TASKS)
        self.assertIn("Publish verified model atomically", MODEL_DOWNLOAD_TASKS)
        self.assertIn("no_log: true", MODEL_DOWNLOAD_TASKS)

    def test_deployment_stages_civitai_token_outside_inventory(self):
        self.assertIn("[System.Security.SecureString]$CivitaiToken", DEPLOY)
        self.assertIn("civitai_token_file = $civitaiTokenWsl", DEPLOY)
        self.assertNotIn("civitai_token =", DEPLOY)
        self.assertIn("model_downloads_enabled = -not $SkipModelDownloads", DEPLOY)


if __name__ == "__main__":
    unittest.main()
