"""Regression checks for the Azure worker provisioning contract: infrastructure
defaults, network policy, RAID, playbook order, pinned tools, the model and LoRA
manifest, Caddy, and the imago handoff."""

import json
from pathlib import Path
import re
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
SHELL_TASKS = (ROOT / "ansible" / "tasks" / "shell.yml").read_text()
CADDY_TASKS = (ROOT / "ansible" / "tasks" / "caddy.yml").read_text()
CADDY_SERVICE = (
    ROOT / "ansible" / "templates" / "caddy.service.j2"
).read_text()
IMAGO_TASKS = (
    ROOT / "ansible" / "tasks" / "imago.yml"
).read_text()
IMAGO_INSTALLER_PATH = (
    ROOT.parent / "app" / "deploy" / "install-imago-service.sh"
)
IMAGO_INSTALLER = IMAGO_INSTALLER_PATH.read_text()
MODEL_TASKS = (ROOT / "ansible" / "tasks" / "models.yml").read_text()
MODEL_DOWNLOAD_TASKS = (
    ROOT / "ansible" / "tasks" / "download-model.yml"
).read_text()
MODEL_MANIFEST = (ROOT / "models.yml").read_text()
INDEPENDENT_CHARACTER_COLLECTION_PATH = (
    ROOT
    / "lora-catalog"
    / "krea2"
    / "independent-characters"
    / ".imago-collection.json"
)
INDEPENDENT_CHARACTER_METADATA_PATH = (
    ROOT
    / "lora-catalog"
    / "krea2"
    / "independent-characters"
    / ".imago-metadata.json"
)
STYLE_COLLECTION_PATH = (
    ROOT / "lora-catalog" / "krea2" / "styles" / ".imago-collection.json"
)
STYLE_METADATA_PATH = (
    ROOT / "lora-catalog" / "krea2" / "styles" / ".imago-metadata.json"
)
#: Every published LoRA collection: ``lora-catalog/<family>/<collection>/``.
LORA_COLLECTION_PATHS = tuple(sorted(ROOT.glob("lora-catalog/*/*/.imago-collection.json")))
LORA_METADATA_PATHS = tuple(sorted(ROOT.glob("lora-catalog/*/*/.imago-metadata.json")))
LORA_EVALUATION_PATHS = tuple(sorted(ROOT.glob("lora-catalog/*/*/.imago-evaluation.json")))
BICEP = (ROOT / "azure" / "main.bicep").read_text()
DEPLOY = (ROOT / "azure" / "deploy.ps1").read_text()
HOST_EXAMPLE = (ROOT / "azure" / "host.example.psd1").read_text()
IGNORE_RULES = (ROOT.parent / ".gitignore").read_text()
GITATTRIBUTES = (ROOT.parent / ".gitattributes").read_text()


class WorkerContractTests(unittest.TestCase):
    def test_worker_imports_raid_tasks_for_four_luns(self):
        self.assertIn("ansible.builtin.import_tasks: tasks/raid.yml", PLAYBOOK)
        self.assertIn("force_handlers: true", PLAYBOOK)
        self.assertIn("raid_device: /dev/md/imago-data", PLAYBOOK)
        for lun in range(4):
            self.assertIn(f"      - {lun}", PLAYBOOK)
        self.assertIn("ansible.builtin.wait_for_connection", PLAYBOOK)

    def test_bicep_defaults_to_four_128_gib_standard_ssd_disks(self):
        self.assertIn("diskControllerType: 'SCSI'", BICEP)
        self.assertIn("var dataDiskCount = 4", BICEP)
        self.assertIn("param dataDiskSizeGB int = 128", BICEP)
        self.assertIn(
            "param dataDiskStorageAccountType string = 'StandardSSD_LRS'", BICEP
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
            "[string]$DataDiskStorageAccountType = 'StandardSSD_LRS'", DEPLOY
        )
        self.assertIn("vmPriority = @{ value = $VmPriority }", DEPLOY)
        self.assertIn("dataDiskSizeGB = @{ value = $DataDiskSizeGB }", DEPLOY)
        self.assertIn(
            "value = $DataDiskStorageAccountType", DEPLOY
        )

    def test_os_disk_size_is_configurable_without_changing_the_default(self):
        self.assertIn("param osDiskSizeGB int = 64", BICEP)
        self.assertIn("diskSizeGB: osDiskSizeGB", BICEP)
        self.assertIn("output osDiskSizeGB int = osDiskSizeGB", BICEP)
        self.assertIn("[int]$OsDiskSizeGB = 64", DEPLOY)
        self.assertIn("osDiskSizeGB = @{ value = $OsDiskSizeGB }", DEPLOY)

    def test_host_profiles_are_local_and_the_example_has_placeholders(self):
        self.assertIn("infra/azure/hosts/", IGNORE_RULES)
        self.assertEqual(
            list((ROOT / "azure").glob("deploy-*.ps1")),
            [],
            "per-host wrappers belong in ignored hosts/<vm-name>.psd1 files",
        )
        self.assertIn("Import-PowerShellDataFile ./hosts/<vm-name>.psd1", HOST_EXAMPLE)
        self.assertIn("./deploy.ps1 @p", HOST_EXAMPLE)
        for expected in (
            "SubscriptionId = '00000000-0000-0000-0000-000000000000'",
            "AdminUsername = 'azureuser'",
            "SshPort = 2222",
            "SshPublicKeyFile = ",
            "SshPrivateKeyFile = ",
            "VmTags = @{",
        ):
            self.assertIn(expected, HOST_EXAMPLE)
        self.assertNotIn("SshSourceAddressPrefix =", HOST_EXAMPLE)
        self.assertIn("-GuestConfigurationTags models", HOST_EXAMPLE)

    def test_deployment_prompts_for_missing_model_tokens(self):
        self.assertIn("Read-Host 'Civitai API token' -AsSecureString", DEPLOY)
        self.assertIn("Read-Host 'Hugging Face read token' -AsSecureString", DEPLOY)
        self.assertLess(
            DEPLOY.index("Read-Host 'Civitai API token'"),
            DEPLOY.index("CivitaiToken is required for model downloads"),
        )

    def test_vm_tags_are_forwarded_to_the_bicep_vm_resource(self):
        self.assertIn("param vmTags object = {}", BICEP)
        self.assertIn("tags: vmTags", BICEP)
        self.assertIn("[hashtable]$VmTags = @{}", DEPLOY)
        self.assertIn("vmTags = @{ value = $VmTags }", DEPLOY)
        self.assertIn('"@$deploymentParameterFile"', DEPLOY)

    def test_deployment_uses_and_removes_an_arm_parameter_file(self):
        self.assertIn("deploymentParameters.json#", DEPLOY)
        self.assertIn("$deploymentParameters | ConvertTo-Json -Depth 10", DEPLOY)
        self.assertIn("[System.Text.UTF8Encoding]::new($false)", DEPLOY)
        self.assertIn("Remove-Item -LiteralPath $deploymentParameterFile", DEPLOY)

    def test_deployment_prefers_bundled_python_azure_cli(self):
        bundled_python = (
            "$bundledPython = "
            "'C:\\Program Files\\Microsoft SDKs\\Azure\\CLI2\\python.exe'"
        )
        self.assertIn(bundled_python, DEPLOY)
        self.assertIn("Prefix = @('-IBm', 'azure.cli')", DEPLOY)
        self.assertLess(
            DEPLOY.index(bundled_python),
            DEPLOY.index("foreach ($name in @('az.cmd', 'az'))"),
        )

    def test_standard_security_type_is_applied_only_at_vm_creation(self):
        self.assertIn("param applyStandardSecurityType bool = true", BICEP)
        self.assertIn("securityProfile: applyStandardSecurityType ?", BICEP)
        self.assertIn("function Test-AzureVmExists", DEPLOY)
        self.assertIn("'--query', '[].name'", DEPLOY)
        self.assertIn("[string]$_ -ieq $Name", DEPLOY)
        self.assertNotIn("[?name=='$Name']", DEPLOY)
        self.assertIn(
            "applyStandardSecurityType = @{ value = $applyStandardSecurityType }",
            DEPLOY,
        )
        self.assertIn("function Get-AzureVmDataDisks", DEPLOY)
        self.assertIn(
            "storageProfile.dataDisks[].{lun:lun,name:name,id:managedDisk.id}",
            DEPLOY,
        )
        self.assertIn("'disk', 'show'", DEPLOY)
        self.assertIn(
            "'--query', '{id:id,name:name,diskSizeGB:diskSizeGB,sku:sku.name}'",
            DEPLOY,
        )
        self.assertIn("function Assert-AzureVmDataDiskContract", DEPLOY)
        self.assertIn("$matches[0].Id -ne $expectedId", DEPLOY)
        self.assertIn("Where-Object { $_.Lun -eq $index }", DEPLOY)
        self.assertIn("$matches[0].Sku -ne $Sku", DEPLOY)
        self.assertIn(
            "managed disk contract. Expected",
            DEPLOY,
        )

    def test_cloud_init_is_applied_only_at_vm_creation_without_extensions(self):
        self.assertIn("param applyBootstrapCustomData bool = true", BICEP)
        self.assertIn("customData: base64(configureSshCloudInit)", BICEP)
        self.assertIn("applyBootstrapCustomData ?", BICEP)
        self.assertIn(
            "applyBootstrapCustomData = @{ value = $applyBootstrapCustomData }",
            DEPLOY,
        )
        self.assertNotIn("virtualMachines/extensions", BICEP)
        self.assertNotIn("Microsoft.Azure.Extensions", BICEP)
        self.assertNotIn("CustomScript", BICEP)

    def test_deployment_accepts_rfc4716_public_keys(self):
        self.assertIn("BEGIN SSH2 PUBLIC KEY", DEPLOY)
        self.assertIn("-i -m RFC4716", DEPLOY)

    def test_deployment_validates_cidr_octets_and_propagates_cli_failures(self):
        self.assertIn("[System.Net.IPAddress]::TryParse", DEPLOY)
        self.assertIn(
            "[System.Net.Sockets.AddressFamily]::InterNetwork",
            DEPLOY,
        )
        self.assertIn("'vm', 'list'", DEPLOY)
        self.assertIn(
            "Azure CLI failed while checking VM existence",
            DEPLOY,
        )

    def test_windows_paths_are_converted_without_shell_backslash_loss(self):
        self.assertIn(
            "& $script:Wsl.Source --exec wslpath -a $Path",
            DEPLOY,
        )
        self.assertIn(
            "$script:Wsl.Source --exec sh -c",
            DEPLOY,
        )
        self.assertIn(
            "$script:Wsl.Source --exec $script:AnsibleExecutable",
            DEPLOY,
        )
        self.assertNotIn("& $script:Wsl.Source cp --", DEPLOY)
        self.assertNotIn("& $script:Wsl.Source chmod ", DEPLOY)
        self.assertNotIn("& $script:Wsl.Source rm ", DEPLOY)

    def test_ssh_uses_the_configured_port_at_guest_subnet_and_nic(self):
        self.assertIn("@minValue(1024)\n@maxValue(65535)\nparam sshPort int\n", BICEP)
        self.assertNotIn("var sshPort", BICEP)
        self.assertIn("[int]$SshPort,", DEPLOY)
        self.assertIn("sshPort = @{ value = $SshPort }", DEPLOY)
        self.assertIn("$deployedSshPort -ne $SshPort", DEPLOY)
        self.assertIn("resource subnetNetworkSecurityGroup", BICEP)
        self.assertIn("resource nicNetworkSecurityGroup", BICEP)
        self.assertEqual(BICEP.count("securityRules: networkSecurityRules"), 2)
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
        self.assertIn("ansible_port: 2222", INVENTORY)
        self.assertIn("ansible_port = $deployedSshPort", DEPLOY)

    def test_http_and_https_are_open_at_subnet_and_nic(self):
        self.assertIn("var networkSecurityRules = [", BICEP)
        self.assertIn("name: 'AllowHttpFromInternet'", BICEP)
        self.assertIn("name: 'AllowHttpsFromInternet'", BICEP)
        self.assertIn("priority: 110", BICEP)
        self.assertIn("priority: 120", BICEP)
        self.assertIn("sourceAddressPrefix: 'Internet'", BICEP)
        self.assertIn("destinationPortRange: '80'", BICEP)
        self.assertIn("destinationPortRange: '443'", BICEP)
        self.assertEqual(BICEP.count("securityRules: networkSecurityRules"), 2)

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
        self.assertIn("raid_created_this_run: false", RAID_TASKS)
        self.assertIn("raid_created_this_run: true", RAID_TASKS)
        self.assertIn(
            "raid_allow_format_existing | default(false) | bool",
            RAID_TASKS,
        )
        self.assertIn(
            "create it from four proven-empty disks",
            RAID_TASKS,
        )
        self.assertNotIn(
            "raid_filesystem_type.stdout == raid_filesystem\n"
            "        or raid_allow_create",
            RAID_TASKS,
        )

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
        self.assertNotIn("SkipRaidConfiguration", DEPLOY)
        self.assertIn("[switch]$SkipGuestConfiguration", DEPLOY)
        self.assertIn("[string]$AdminUsername,", DEPLOY)
        self.assertIn("param adminUsername string\n", BICEP)
        self.assertIn("$outputs.publicIpAddress.value", DEPLOY)
        self.assertIn("raid_allow_create = $true", DEPLOY)
        self.assertIn(
            "raid_allow_format_existing = [bool]$AllowExistingRaidFormat",
            DEPLOY,
        )
        self.assertIn("[switch]$AllowExistingRaidFormat", DEPLOY)
        self.assertIn("$script:Wsl.Source --exec chmod 0600", DEPLOY)
        self.assertIn("$script:Wsl.Source --exec rm -rf", DEPLOY)
        self.assertIn("command -v ansible-playbook", DEPLOY)
        self.assertIn("command -v uvx", DEPLOY)
        self.assertIn(
            "& $script:Wsl.Source --exec $script:AnsibleExecutable",
            DEPLOY,
        )
        self.assertGreaterEqual(PLAYBOOK.count("- always"), 7)
        self.assertLess(
            DEPLOY.index("'deployment', 'group', 'create'"),
            DEPLOY.index(
                "& $script:Wsl.Source --exec $script:AnsibleExecutable"
            ),
        )

    def test_playbook_orders_raid_models_and_imago(self):
        imports = [
            "tasks/system.yml",
            "tasks/nvidia.yml",
            "tasks/raid.yml",
            "tasks/developer-tools.yml",
            "tasks/shell.yml",
            "tasks/caddy.yml",
            "tasks/models.yml",
            "tasks/imago.yml",
        ]
        for task_file in imports:
            self.assertIn(f"ansible.builtin.import_tasks: {task_file}", PLAYBOOK)
        self.assertLess(
            PLAYBOOK.index("tasks/raid.yml"),
            PLAYBOOK.index("tasks/caddy.yml"),
        )
        self.assertLess(
            PLAYBOOK.index("tasks/developer-tools.yml"),
            PLAYBOOK.index("tasks/shell.yml"),
        )
        self.assertLess(
            PLAYBOOK.index("tasks/shell.yml"),
            PLAYBOOK.index("tasks/caddy.yml"),
        )
        self.assertLess(
            PLAYBOOK.index("tasks/caddy.yml"),
            PLAYBOOK.index("tasks/models.yml"),
        )
        self.assertLess(
            PLAYBOOK.index("tasks/models.yml"),
            PLAYBOOK.index("tasks/imago.yml"),
        )
        self.assertEqual(
            PLAYBOOK.rfind("ansible.builtin.import_tasks:"),
            PLAYBOOK.index("ansible.builtin.import_tasks: tasks/imago.yml"),
        )

    def test_system_dependencies_include_requested_build_and_auth_tools(self):
        self.assertIn("build-essential", SYSTEM_TASKS)
        self.assertIn("      - gh", SYSTEM_TASKS)
        self.assertIn("python3-dev", SYSTEM_TASKS)
        self.assertIn("rsync", SYSTEM_TASKS)
        self.assertIn("zsh", SYSTEM_TASKS)
        self.assertIn("linux-headers-{{ ansible_facts.kernel }}", SYSTEM_TASKS)
        self.assertIn("gh\n      - --version", SYSTEM_TASKS)

    def test_playbook_uses_namespaced_ansible_facts(self):
        self.assertIn('ansible_facts.system == "Linux"', PLAYBOOK)
        self.assertIn('ansible_facts.os_family == "Debian"', PLAYBOOK)
        self.assertIn("ansible_facts.architecture == 'x86_64'", DEVELOPER_TASKS)
        self.assertIn("ansible_facts.architecture == 'x86_64'", CADDY_TASKS)
        for deprecated_fact in (
            "ansible_system",
            "ansible_os_family",
            "ansible_kernel",
            "ansible_architecture",
        ):
            self.assertNotIn(deprecated_fact, PLAYBOOK)
            self.assertNotIn(deprecated_fact, SYSTEM_TASKS)
            self.assertNotIn(deprecated_fact, DEVELOPER_TASKS)
            self.assertNotIn(deprecated_fact, CADDY_TASKS)

    def test_nvidia_uses_the_cuda_repository_without_an_extension(self):
        self.assertIn("cuda-keyring_1.1-1_all.deb", PLAYBOOK)
        self.assertIn(
            "nvidia_cuda_keyring_sha256: "
            "d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba",
            PLAYBOOK,
        )
        self.assertIn(
            'checksum: "sha256:{{ nvidia_cuda_keyring_sha256 }}"',
            NVIDIA_TASKS,
        )
        self.assertIn("dpkg-query", NVIDIA_TASKS)
        install_task = NVIDIA_TASKS[
            NVIDIA_TASKS.index("- name: Install the CUDA driver and toolkit") :
            NVIDIA_TASKS.index("- name: Reboot after installing the NVIDIA driver")
        ]
        self.assertNotIn("when:", install_task)
        self.assertIn("nvidia_cuda_install.changed", NVIDIA_TASKS)
        self.assertIn("- '10de:'", NVIDIA_TASKS)
        self.assertIn("      - cuda", NVIDIA_TASKS)
        self.assertIn("      - nvidia-open", NVIDIA_TASKS)
        self.assertIn("nvidia-smi", NVIDIA_TASKS)
        self.assertIn("ansible.builtin.reboot", NVIDIA_TASKS)
        self.assertIn("nvidia_manage_reboot | default(true) | bool", NVIDIA_TASKS)
        self.assertIn("ansible.builtin.meta: end_play", NVIDIA_TASKS)

    def test_go_node_24_and_copilot_cli_are_installed(self):
        self.assertIn("go_version: '1.26.5'", PLAYBOOK)
        self.assertIn("go1.26.5.linux-amd64.tar.gz", PLAYBOOK)
        self.assertIn("go_archive_size: 66879095", PLAYBOOK)
        self.assertIn(
            "5c2c3b16caefa1d968a94c1daca04a7ca301a496d9b086e17ad77bb81393f053",
            PLAYBOOK,
        )
        self.assertIn("checksum: \"sha256:{{ go_archive_sha256 }}\"", DEVELOPER_TASKS)
        self.assertIn("path: /usr/local/go", DEVELOPER_TASKS)
        self.assertIn("dest: /etc/profile.d/golang.sh", DEVELOPER_TASKS)
        self.assertIn("- /usr/local/bin/go", DEVELOPER_TASKS)
        self.assertLess(
            DEVELOPER_TASKS.index("Require the exact Go archive size"),
            DEVELOPER_TASKS.index("Remove an existing Go installation"),
        )
        self.assertLess(
            DEVELOPER_TASKS.index("Remove an existing Go installation"),
            DEVELOPER_TASKS.index("Extract Go under the official installation root"),
        )
        self.assertIn("nvm_version: v0.40.6", PLAYBOOK)
        self.assertIn(
            "nvm_installer_sha256: "
            "2ef7e8d4373c1ffd70daa55f919f629e98a619543ffc0a8d892d77a5247e50e4",
            PLAYBOOK,
        )
        self.assertIn(
            "nvm_revision: b6cf55f6adf3b953d0e5e00a4049444e300e3af8",
            PLAYBOOK,
        )
        self.assertIn(
            'checksum: "sha256:{{ nvm_installer_sha256 }}"',
            DEVELOPER_TASKS,
        )
        self.assertNotIn("curl -o-", DEVELOPER_TASKS)
        self.assertIn(
            "(nvm_revision_verify.stdout | trim) != nvm_revision",
            DEVELOPER_TASKS,
        )
        self.assertIn("node_major_version: '24'", PLAYBOOK)
        self.assertIn("nvm install", DEVELOPER_TASKS)
        self.assertIn("nvm version {{ node_major_version | quote }} || true", DEVELOPER_TASKS)
        self.assertIn("npm install -g @github/copilot", DEVELOPER_TASKS)
        self.assertIn("become_user: \"{{ worker_admin_user }}\"", DEVELOPER_TASKS)

    def test_zsh_oh_my_zsh_and_plugins_are_pinned_and_managed(self):
        expected_pins = (
            "b54a71977574cfcf659cc2f15a5e6422f17a8da7",
            "85919cd1ffa7d2d5412f6d3fe437ebdbeeec4fc5",
            "c4d95591843d49838b7ad30081e7aba3135a6703",
        )
        for expected_pin in expected_pins:
            self.assertIn(expected_pin, PLAYBOOK)
        self.assertIn("https://github.com/ohmyzsh/ohmyzsh.git", PLAYBOOK)
        self.assertIn("zsh-users/zsh-autosuggestions.git", PLAYBOOK)
        self.assertIn("zsh-users/zsh-syntax-highlighting.git", PLAYBOOK)
        self.assertIn("ansible.builtin.git:", SHELL_TASKS)
        self.assertIn('dest: "{{ worker_admin_home }}/.oh-my-zsh"', SHELL_TASKS)
        self.assertIn("force: false", SHELL_TASKS)
        self.assertIn("ansible.builtin.copy:", SHELL_TASKS)
        self.assertIn("content: |", SHELL_TASKS)
        self.assertIn("* text=auto eol=lf", GITATTRIBUTES)
        self.assertIn("*.j2 text eol=lf", GITATTRIBUTES)
        self.assertIn("shell: /usr/bin/zsh", SHELL_TASKS)
        self.assertIn("/usr/bin/zsh\n      - -n", SHELL_TASKS)
        self.assertIn('export ZSH="$HOME/.oh-my-zsh"', SHELL_TASKS)
        self.assertIn('ZSH_THEME="agnoster"', SHELL_TASKS)
        self.assertIn("zstyle ':omz:update' mode disabled", SHELL_TASKS)
        self.assertIn("git\n        kubectl\n        zsh-autosuggestions", SHELL_TASKS)
        self.assertLess(
            SHELL_TASKS.index("zsh-autosuggestions"),
            SHELL_TASKS.index("zsh-syntax-highlighting"),
        )
        self.assertIn('export HF_HOME="/data/hf/cache"', SHELL_TASKS)
        self.assertIn('export NVM_DIR="$HOME/.nvm"', SHELL_TASKS)
        self.assertIn('source "$NVM_DIR/nvm.sh"', SHELL_TASKS)
        self.assertNotIn("bash_completion", SHELL_TASKS)

    def test_model_manifest_pins_requested_assets_and_integrity(self):
        requested_destinations = (
            "diffusion_models/krea2/krea2-moody-mix__v7.0-bf16.safetensors",
            "controlnet/krea2/krea2-depth-control-lora__21889413.safetensors",
            "depth_anything/Depth-Anything-V2-Large-hf__7581137e/config.json",
            (
                "depth_anything/Depth-Anything-V2-Large-hf__7581137e/"
                "model.safetensors"
            ),
            (
                "depth_anything/Depth-Anything-V2-Large-hf__7581137e/"
                "preprocessor_config.json"
            ),
            "diffusion_models/krea2/krea2-turbo__bf16.safetensors",
            "vae/qwen-image-16ch__bf16.safetensors",
            "text_encoders/qwen3-vl-4b__bf16.safetensors",
            "SEEDVR2/seedvr2_ema_7b_fp16.safetensors",
            "SEEDVR2/ema_vae_fp16.safetensors",
            "upscale_models/4x-UltraSharpV2_Lite.pth",
            "upscale_models/2xNomosUni_esrgan_multijpg.safetensors",
            "upscale_models/4xFaceUpDAT.pth",
            "upscale_models/4xFaceUpSharpDAT.pth",
            "upscale_models/4xNomos2_hq_atd.safetensors",
            "upscale_models/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
            "upscale_models/1x-SuperScale_RPLKSR_S.safetensors",
            "loras/_internal/krea2/conradlocke-identity-edit__v2.0.0.safetensors",
            "loras/_internal/krea2/krea2-turbo-distill-4step__v1.1.0.safetensors",
            "loras/_internal/krea2/krea2-turbo-sda__v1.0.0.safetensors",
            "loras/krea2/styles/krea2-atmospheric-photography__v1.0.0.safetensors",
            "loras/krea2/styles/v0id-krea2__v1.0.0.safetensors",
            "loras/krea2/styles/mjcn-style__v1.0.0.safetensors",
            "loras/krea2/styles/ray-cinematic-film__v1.0.0.safetensors",
            "loras/krea2/styles/ray-fujifilm__v1.0.0.safetensors",
            "loras/krea2/styles/redbook-portrait__v2.0.0.safetensors",
            "loras/krea2/independent-characters/nana-ming-zhu__v1.0.0.safetensors",
            (
                "loras/krea2/independent-characters/"
                "zixuan-golden-magnolia__v1.0.0.safetensors"
            ),
            "loras/krea2/independent-characters/bss-mila__v1.0.0.safetensors",
            "loras/krea2/independent-characters/vivian-shanghai-noir__v1.0.0.safetensors",
            (
                "loras/krea2/independent-characters/"
                "xiao-xi-hangzhou-morning__v1.0.0.safetensors"
            ),
            "loras/krea2/independent-characters/yanxi-chinese-glamour__v1.0.0.safetensors",
            "loras/krea2/independent-characters/linglan-dragon-grace__v1.0.0.safetensors",
            (
                "loras/krea2/independent-characters/"
                "ricks-versatile-beauty__v2.0.0.safetensors"
            ),
            "loras/krea2/independent-characters/nari__v1.0.0.safetensors",
            "loras/krea2/independent-characters/jungnago__v1.0.0.safetensors",
        )
        for destination in requested_destinations:
            self.assertIn(f"destination: {destination}", MODEL_MANIFEST)
        self.assertIn("models/3339723?fileId=3226331", MODEL_MANIFEST)
        self.assertIn("models/3327891?fileId=3213802", MODEL_MANIFEST)
        self.assertIn("models/3166887?fileId=3047319", MODEL_MANIFEST)
        self.assertIn("models/3159194?fileId=3039784", MODEL_MANIFEST)
        self.assertIn("size_bytes: 161062624", MODEL_MANIFEST)
        self.assertIn(
            "d06102f91747a0f9dd3bdbb05fcb2d40339ae3558806b38a11b4a8e242c26591",
            MODEL_MANIFEST,
        )
        self.assertIn("size_bytes: 457112216", MODEL_MANIFEST)
        self.assertIn(
            "d2b95713c94abc438a41720533db3682b7270c89ff07964c5827ba118da80de0",
            MODEL_MANIFEST,
        )
        self.assertIn("size_bytes: 228616016", MODEL_MANIFEST)
        self.assertIn(
            "cccfba787875ba22abaf9e5bb21d1fcfd2c4fa9b494a120251eb9913a2ac3003",
            MODEL_MANIFEST,
        )
        self.assertIn("models/3207721?fileId=3089269", MODEL_MANIFEST)
        self.assertIn("models/3204122?fileId=3085557", MODEL_MANIFEST)
        self.assertIn("models/3087625?fileId=2967472", MODEL_MANIFEST)
        self.assertIn("models/3197938?fileId=3079007", MODEL_MANIFEST)
        self.assertIn("models/3277742?fileId=3161824", MODEL_MANIFEST)
        self.assertIn("models/3249019?fileId=3131921", MODEL_MANIFEST)
        self.assertIn("models/3269507?fileId=3153289", MODEL_MANIFEST)
        self.assertIn("models/3287460?fileId=3171840", MODEL_MANIFEST)
        self.assertIn("models/3205596?fileId=3087089", MODEL_MANIFEST)
        self.assertIn("models/3099949?fileId=2979656", MODEL_MANIFEST)
        self.assertIn(
            "resolve/269e1e4266b89bbabdc64a4f8cebfa0b7254078a/"
            "krea2_style_reference.safetensors",
            MODEL_MANIFEST,
        )
        self.assertIn("size_bytes: 457111760", MODEL_MANIFEST)
        self.assertIn(
            "f50df5a9e62e4be8aa926a63dd5bb1a64770c4004f763c1208007ae13daa82b8",
            MODEL_MANIFEST,
        )
        downloads = [
            asset
            for asset in re.split(r"(?m)^  - name: ", MODEL_MANIFEST)[1:]
            if re.search(r"(?m)^    url:", asset)
        ]
        self.assertTrue(downloads)
        for asset in downloads:
            with self.subTest(asset=asset.splitlines()[0]):
                self.assertEqual(
                    len(re.findall(r"(?m)^    sha256: [0-9a-f]{64}$", asset)),
                    1,
                )
                self.assertEqual(
                    len(re.findall(r"(?m)^    size_bytes: [1-9][0-9]*$", asset)),
                    1,
                )
        self.assertNotIn("/resolve/main/", MODEL_MANIFEST)
        self.assertNotIn("token=", MODEL_MANIFEST.lower())
        self.assertIn(
            'loop: "{{ model_assets + lora_assets }}"',
            MODEL_TASKS,
        )
        self.assertNotIn("model-blueprint.yml", PLAYBOOK)
        self.assertIn("| unique", MODEL_TASKS)

    def test_independent_character_catalog_is_installed_after_weights(self):
        collection = json.loads(
            INDEPENDENT_CHARACTER_COLLECTION_PATH.read_text(encoding="utf-8")
        )
        metadata = json.loads(
            INDEPENDENT_CHARACTER_METADATA_PATH.read_text(encoding="utf-8")
        )
        expected_ids = {
            "nana-ming-zhu",
            "zixuan-golden-magnolia",
            "bss-mila",
            "vivian-shanghai-noir",
            "xiao-xi-hangzhou-morning",
            "yanxi-chinese-glamour",
            "linglan-dragon-grace",
            "ricks-versatile-beauty",
            "nari",
            "jungnago",
            "elaine-zhongchuxi",
            "irene-yun0608",
            "seo-jayeong",
            "wen-shinn",
            "haein-lin06",
            "itsjust-stila",
            "ivylee1912",
            "junjihyun85",
            "ms-kuan",
        }

        self.assertEqual(collection["id"], "independent-characters")
        self.assertEqual(metadata["collection"], "independent-characters")
        self.assertEqual(collection["kind"], "character")
        self.assertEqual(collection["selection"], "single")
        self.assertEqual(
            {item["id"] for item in collection["items"]},
            expected_ids,
        )
        self.assertEqual(
            {item["id"] for item in metadata["items"]},
            expected_ids,
        )
        for item in collection["items"]:
            destination = f"loras/krea2/independent-characters/{item['path']}"
            self.assertIn(f"destination: {destination}", MODEL_MANIFEST)
            source = next(
                source
                for source in metadata["items"]
                if source["id"] == item["id"]
            )
            self.assertIn(source["source"]["sha256"], MODEL_MANIFEST)

        mila = next(item for item in metadata["items"] if item["id"] == "bss-mila")
        self.assertIn("Non-commercial use only", mila["guidance"])
        self.assertIn("credit is required", mila["guidance"])
        self.assertIn("derivatives are not allowed", mila["guidance"])
        nari = next(item for item in metadata["items"] if item["id"] == "nari")
        self.assertIn("Civitai rental use only", nari["guidance"])
        self.assertIn("forbids derivatives", nari["guidance"])
        sensitive = {
            item["id"]
            for item in collection["items"]
            if item.get("sensitive")
        }
        self.assertEqual(
            sensitive,
            {
                "xiao-xi-hangzhou-morning",
                "yanxi-chinese-glamour",
                "haein-lin06",
                "itsjust-stila",
            },
        )
        self.assertIn("lora_catalog_files is sequence", MODEL_TASKS)
        self.assertIn(
            "Install verified LoRA catalog files",
            MODEL_TASKS,
        )
        self.assertIn(
            "!= '.imago-evaluation.json'",
            MODEL_TASKS,
        )
        self.assertLess(
            MODEL_TASKS.index("Install pinned model assets"),
            MODEL_TASKS.index("Install verified LoRA catalog files"),
        )
        self.assertIn(
            "lora-catalog/krea2/independent-characters/.imago-collection.json",
            MODEL_MANIFEST,
        )
        self.assertIn(
            "lora-catalog/krea2/independent-characters/.imago-metadata.json",
            MODEL_MANIFEST,
        )

    def test_all_published_lora_catalogs_have_pinned_weights(self):
        collections = {
            path.parent.relative_to(ROOT / "lora-catalog").as_posix(): json.loads(path.read_text(encoding="utf-8"))
            for path in LORA_COLLECTION_PATHS
        }
        metadata = {
            path.parent.relative_to(ROOT / "lora-catalog").as_posix(): json.loads(path.read_text(encoding="utf-8"))
            for path in LORA_METADATA_PATHS
        }

        catalogs = {
            path.relative_to(ROOT / "lora-catalog").as_posix()
            for path in ROOT.glob("lora-catalog/*/*/")
        }
        self.assertTrue(collections)
        self.assertEqual(set(collections), catalogs)
        self.assertEqual(set(metadata), catalogs)
        # Collections belong to a family that a declared bundle renders.
        families = set(re.findall(r"^    family: (\S+)$", MODEL_MANIFEST, re.M))
        self.assertLessEqual({directory.split("/")[0] for directory in catalogs}, families)
        for directory, collection in collections.items():
            self.assertTrue(collection["items"], directory)
            self.assertEqual(
                len({item["id"] for item in collection["items"]}),
                len(collection["items"]),
                directory,
            )
            sources = {
                item["id"]: item
                for item in metadata[directory]["items"]
            }
            self.assertEqual(
                {item["id"] for item in collection["items"]},
                set(sources),
            )
            for item in collection["items"]:
                destination = f"loras/{directory}/{item['path']}"
                self.assertIn(f"destination: {destination}", MODEL_MANIFEST)
                self.assertIn(
                    sources[item["id"]]["source"]["sha256"],
                    MODEL_MANIFEST,
                )
            for filename in (".imago-collection.json", ".imago-metadata.json"):
                self.assertIn(
                    f"source: lora-catalog/{directory}/{filename}",
                    MODEL_MANIFEST,
                )
                self.assertIn(
                    f"destination: loras/{directory}/{filename}",
                    MODEL_MANIFEST,
                )

    def test_style_catalog_centralizes_sensitive_illustration_loras(self):
        collection = json.loads(
            STYLE_COLLECTION_PATH.read_text(encoding="utf-8")
        )
        metadata = json.loads(
            STYLE_METADATA_PATH.read_text(encoding="utf-8")
        )
        self.assertEqual(collection["id"], "styles")
        self.assertEqual(metadata["collection"], "styles")
        self.assertEqual(collection["kind"], "style")
        self.assertEqual(collection["selection"], "multiple")
        self.assertEqual(len(collection["items"]), 17)
        redbook = next(
            item
            for item in collection["items"]
            if item["id"] == "redbook-portrait"
        )
        self.assertFalse(redbook["sensitive"])
        self.assertEqual(redbook["default_strength"], 0.5)
        self.assertEqual(redbook["recommended_min_strength"], 0.5)
        self.assertEqual(redbook["recommended_max_strength"], 0.75)
        redbook_source = next(
            item
            for item in metadata["items"]
            if item["id"] == "redbook-portrait"
        )
        self.assertNotIn("trigger_policy", redbook_source)
        self.assertEqual(redbook_source["trigger_words"], [])
        mjcn = next(
            item for item in collection["items"] if item["id"] == "mjcn-style"
        )
        self.assertFalse(mjcn["sensitive"])
        self.assertEqual(mjcn["default_strength"], 0.8)
        self.assertEqual(mjcn["recommended_min_strength"], 0.6)
        self.assertEqual(mjcn["recommended_max_strength"], 1)
        mjcn_source = next(
            item for item in metadata["items"] if item["id"] == "mjcn-style"
        )
        self.assertEqual(mjcn_source["trigger_policy"], "required_one")
        self.assertEqual(mjcn_source["trigger_words"], ["MJCN_Style"])
        self.assertIn(
            "lora-catalog/krea2/styles/.imago-collection.json",
            MODEL_MANIFEST,
        )
        self.assertIn(
            "lora-catalog/krea2/styles/.imago-metadata.json",
            MODEL_MANIFEST,
        )

    def test_style_catalog_publishes_verified_v0id_defaults(self):
        collection = json.loads(
            STYLE_COLLECTION_PATH.read_text(encoding="utf-8")
        )
        metadata = json.loads(
            STYLE_METADATA_PATH.read_text(encoding="utf-8")
        )
        evaluation = json.loads(
            (
                ROOT
                / "lora-catalog"
                / "krea2"
                / "styles"
                / ".imago-evaluation.json"
            ).read_text(encoding="utf-8")
        )

        item = next(
            item for item in collection["items"] if item["id"] == "v0id"
        )
        self.assertFalse(item["sensitive"])
        self.assertEqual(item["default_strength"], 1)
        self.assertEqual(item["recommended_min_strength"], 1)
        self.assertEqual(item["recommended_max_strength"], 1)
        self.assertEqual(item["max_strength"], 2)

        source = next(
            item for item in metadata["items"] if item["id"] == "v0id"
        )
        self.assertEqual(source["trigger_words"], [])
        self.assertIn(source["source"]["sha256"], MODEL_MANIFEST)
        self.assertIn("1.5 to 2.0", source["guidance"])
        self.assertIn("flat archival", source["guidance"])

        contract = next(
            item for item in evaluation["items"] if item["id"] == "v0id"
        )
        self.assertEqual(contract["profile"], "style.cinematic@1")
        self.assertEqual(contract["effect_mode"], "style-transfer")
        self.assertEqual(
            contract["target_axis"],
            "style.v0id-cinematic-mood",
        )

    def test_style_catalog_publishes_evaluated_candidate_batch(self):
        collection = json.loads(
            STYLE_COLLECTION_PATH.read_text(encoding="utf-8")
        )
        metadata = json.loads(
            STYLE_METADATA_PATH.read_text(encoding="utf-8")
        )
        evaluation = json.loads(
            (
                ROOT
                / "lora-catalog"
                / "krea2"
                / "styles"
                / ".imago-evaluation.json"
            ).read_text(encoding="utf-8")
        )
        items = {item["id"]: item for item in collection["items"]}
        sources = {item["id"]: item for item in metadata["items"]}
        contracts = {item["id"]: item for item in evaluation["items"]}
        expected = {
            "krea2-midjourney": (0.7, []),
            "kreafactory": (0.75, ["Bradhamel art style"]),
        }

        for item_id, (default_strength, trigger_words) in expected.items():
            self.assertEqual(items[item_id]["default_strength"], default_strength)
            self.assertFalse(items[item_id]["sensitive"])
            self.assertEqual(sources[item_id]["trigger_words"], trigger_words)
            self.assertIn(sources[item_id]["source"]["sha256"], MODEL_MANIFEST)
            self.assertEqual(contracts[item_id]["effect_mode"], "style-transfer")
            self.assertEqual(
                contracts[item_id]["strength_protocol"],
                "off-default",
            )
            if trigger_words:
                self.assertEqual(
                    sources[item_id]["trigger_policy"],
                    "required_one",
                )
                self.assertEqual(
                    contracts[item_id]["trigger_strategy"],
                    "selected-one",
                )
            else:
                self.assertNotIn("trigger_policy", sources[item_id])

    def test_style_metadata_documents_specialty_aware_capabilities(self):
        metadata = json.loads(
            STYLE_METADATA_PATH.read_text(encoding="utf-8")
        )
        sources = {item["id"]: item for item in metadata["items"]}

        self.assertEqual(len(sources), 17)
        for source in sources.values():
            self.assertTrue(source["guidance"])
            self.assertTrue(
                source["translations"]["zh-CN"]["guidance"]
            )

        expected_capabilities = {
            "atmospheric-photography": "visible sun shafts",
            "v0id": "lighting effect",
            "krea2-midjourney": "aluminum robot",
            "wetness": "bidirectional material control",
        }
        for item_id, capability in expected_capabilities.items():
            self.assertIn(capability, sources[item_id]["guidance"])

    def test_promoted_civitai_styles_match_verified_sources_and_probe_defaults(self):
        collection = json.loads(STYLE_COLLECTION_PATH.read_text(encoding="utf-8"))
        metadata = json.loads(STYLE_METADATA_PATH.read_text(encoding="utf-8"))
        items = {item["id"]: item for item in collection["items"]}
        sources = {item["id"]: item for item in metadata["items"]}
        expected = {
            "filament-art": (
                "filament-art__v1.0.0.safetensors", 1, (1, 1.4),
                ["filament"],
                "57d47d3424ebe78776139ec8ef1ad392e5521bd85f6e7674959851caf3b88533",
            ),
            "timboris": (
                "timboris__v1.0.0.safetensors", 1, (1, 1.2), [],
                "cddfcc1cd062200d51fd0ab44a09a942309e0bdb57cde866de94fdf6827e952b",
            ),
            "wanimal-style": (
                "wanimal-style__v1.0.0.safetensors", 1, (0.6, 1), [],
                "e40c39a41a0ad023d30247a8dbd4a9608f2d29ccf7a95154ce72def258a11a55",
            ),
            "luna-atlantis": (
                "luna-atlantis__v1.0.0.safetensors", 0.4, (0.4, 0.7),
                ["luna_atlantis, a photography by luna_atlantis"],
                "8e6f94f1092d46becdb5a7d7e3da7335a1d5d49323d265b3379a65b416e947b1",
            ),
        }
        for item_id, (filename, strength, bounds, triggers, digest) in expected.items():
            with self.subTest(item_id=item_id):
                item = items[item_id]
                source = sources[item_id]
                self.assertEqual(item["path"], filename)
                self.assertEqual(item["default_strength"], strength)
                self.assertEqual(
                    (item["recommended_min_strength"], item["recommended_max_strength"]),
                    bounds,
                )
                self.assertEqual(source["trigger_words"], triggers)
                self.assertEqual(source.get("trigger_policy"), "required_one" if triggers else None)
                self.assertEqual(source["source"]["sha256"], digest)
                self.assertIn(f"destination: loras/krea2/styles/{filename}", MODEL_MANIFEST)
                self.assertIn(f"sha256: {digest}", MODEL_MANIFEST)
        for rejected in ("leena", "nikki", "zjourney", "d2r-cinematic", "poppet"):
            self.assertNotIn(rejected, items)
            self.assertNotIn(rejected, sources)
        self.assertIn("Credit the creator", sources["filament-art"]["guidance"])
        self.assertIn("Credit the creator", sources["timboris"]["guidance"])
        self.assertTrue(items["wanimal-style"]["sensitive"])
        self.assertIn(
            "adult/nude-art bias",
            sources["wanimal-style"]["guidance"],
        )
        self.assertFalse(items["luna-atlantis"]["sensitive"])
        self.assertEqual(
            items["luna-atlantis"]["compatibility"]["base_models"], ["krea2"],
        )
        self.assertEqual(
            sources["luna-atlantis"]["source"]["original_filename"],
            "luna_photography_style_waxa_c1-st8000.safetensors",
        )
        self.assertIn("models/3344795?fileId=3231676", MODEL_MANIFEST)
        self.assertIn("size_bytes: 234680648", MODEL_MANIFEST)
        self.assertIn("sheer lace", sources["luna-atlantis"]["guidance"])

    def test_lora_evaluation_contracts_are_complete_and_installed(self):
        expected = {
            "krea2/characters": ("girlslike", 0),
            "krea2/human-controls": ("human-controls", 14),
            "krea2/image-controls": ("image-controls", 5),
            "krea2/independent-characters": ("independent-characters", 0),
            "krea2/styles": ("styles", 11),
        }
        self.assertEqual(
            {path.parent.relative_to(ROOT / "lora-catalog").as_posix() for path in LORA_EVALUATION_PATHS},
            set(expected),
        )

        for path in LORA_EVALUATION_PATHS:
            payload = json.loads(path.read_text(encoding="utf-8"))
            directory = path.parent.relative_to(ROOT / "lora-catalog").as_posix()
            collection, count = expected[directory]
            self.assertEqual(payload["schema"], 1)
            self.assertEqual(payload["collection"], collection)
            self.assertEqual(len(payload["items"]), count)
            self.assertEqual(
                len({item["id"] for item in payload["items"]}),
                count,
            )
            if not payload["items"]:
                self.assertIn("profile", payload["defaults"])
            source = (
                f"lora-catalog/{directory}/.imago-evaluation.json"
            )
            destination = f"loras/{directory}/.imago-evaluation.json"
            self.assertIn(f"source: {source}", MODEL_MANIFEST)
            self.assertIn(f"destination: {destination}", MODEL_MANIFEST)
        self.assertIn(
            "Install application-compatible LoRA evaluation contracts",
            IMAGO_TASKS,
        )
        self.assertIn(
            'loop: "{{ lora_catalog_files }}"',
            IMAGO_TASKS,
        )
        self.assertIn(
            "== '.imago-evaluation.json'",
            IMAGO_TASKS,
        )
        self.assertIn("remote_src: true", IMAGO_TASKS)
        self.assertLess(
            IMAGO_TASKS.index(
                "Install and start imago with its application-owned installer"
            ),
            IMAGO_TASKS.index(
                "Install application-compatible LoRA evaluation contracts"
            ),
        )

    def test_model_downloads_are_resumable_verified_and_atomic(self):
        self.assertIn("ansible.builtin.include_tasks: download-model.yml", MODEL_TASKS)
        self.assertIn(".part", MODEL_DOWNLOAD_TASKS)
        self.assertIn("--continue-at -", MODEL_DOWNLOAD_TASKS)
        self.assertIn("checksum_algorithm: sha256", MODEL_DOWNLOAD_TASKS)
        self.assertIn("Publish verified model atomically", MODEL_DOWNLOAD_TASKS)
        self.assertNotIn(
            "Remove an invalid installed model",
            MODEL_DOWNLOAD_TASKS,
        )
        self.assertIn("no_log: true", MODEL_DOWNLOAD_TASKS)

    def test_verified_models_are_hashed_only_when_their_record_is_stale(self):
        self.assertIn("model_verification_root: /var/lib/", PLAYBOOK)
        inspect = MODEL_DOWNLOAD_TASKS.index('"Inspect installed model |')
        hashed = MODEL_DOWNLOAD_TASKS.index('"Hash an unrecorded installed model |')
        self.assertIn(
            "get_checksum: false",
            MODEL_DOWNLOAD_TASKS[inspect:hashed],
        )
        self.assertNotIn("checksum_algorithm", MODEL_DOWNLOAD_TASKS[inspect:hashed])
        self.assertIn(
            "- not installed_model_asset_recorded | bool",
            MODEL_DOWNLOAD_TASKS[hashed:],
        )
        # The download script verifies size and SHA-256 itself; the result is
        # not hashed a second time.
        self.assertEqual(MODEL_DOWNLOAD_TASKS.count("checksum_algorithm: sha256"), 1)
        self.assertIn('"Record the verified model |', MODEL_DOWNLOAD_TASKS)

    def test_deployment_stages_civitai_token_outside_inventory(self):
        self.assertIn("[System.Security.SecureString]$CivitaiToken", DEPLOY)
        self.assertIn("civitai_token_file = $civitaiTokenWsl", DEPLOY)
        self.assertNotIn("civitai_token =", DEPLOY)
        self.assertIn("model_downloads_enabled = -not $SkipModelDownloads", DEPLOY)

    def test_deployment_stages_huggingface_token_outside_inventory(self):
        self.assertIn("[System.Security.SecureString]$HuggingFaceToken", DEPLOY)
        self.assertIn("[switch]$SkipHuggingFaceModels", DEPLOY)
        self.assertIn(
            "huggingface_token_file = $huggingFaceTokenWsl",
            DEPLOY,
        )
        self.assertIn(
            "requested_model_download_authentications = if ($SkipHuggingFaceModels)",
            DEPLOY,
        )
        self.assertNotIn("huggingface_token =", DEPLOY)
        self.assertIn("authentication: huggingface", MODEL_MANIFEST)
        self.assertIn("huggingface_token_file", MODEL_TASKS)
        self.assertIn(
            "model_asset.authentication | default('')",
            MODEL_TASKS,
        )
        self.assertIn("in model_download_authentications", MODEL_TASKS)
        self.assertIn(
            "requested_model_download_authentications",
            PLAYBOOK,
        )
        self.assertIn("[switch]$SkipHuggingFaceModels", DEPLOY)
        self.assertIn("[string[]]$GuestConfigurationTags = @()", DEPLOY)
        self.assertIn("'--tags'", DEPLOY)
        self.assertIn("($GuestConfigurationTags -join ',')", DEPLOY)

    def test_caddy_build_is_pinned_verified_and_installed_with_go(self):
        self.assertIn("caddy_version: v2.11.4", PLAYBOOK)
        self.assertIn("xcaddy_version: v0.4.5", PLAYBOOK)
        self.assertIn("caddy_security_version: v1.1.64", PLAYBOOK)
        self.assertIn("/usr/local/go/bin/go", CADDY_TASKS)
        self.assertIn(
            "github.com/caddyserver/xcaddy/cmd/xcaddy@{{ xcaddy_version }}",
            CADDY_TASKS,
        )
        self.assertIn('"{{ caddy_version }}"', CADDY_TASKS)
        self.assertIn(
            '"{{ caddy_security_module }}@{{ caddy_security_version }}"',
            CADDY_TASKS,
        )
        self.assertIn("list-modules", CADDY_TASKS)
        self.assertIn("--versions", CADDY_TASKS)
        self.assertIn("dest: /usr/bin/caddy", CADDY_TASKS)
        self.assertLess(
            CADDY_TASKS.index("Verify Caddy Security in the newly built binary"),
            CADDY_TASKS.index("Install the verified Caddy binary atomically"),
        )

    def test_caddy_service_is_enabled_but_configuration_is_manual(self):
        self.assertIn("User=caddy", CADDY_SERVICE)
        self.assertIn("Group=caddy", CADDY_SERVICE)
        self.assertIn("ConditionPathExists=/etc/caddy/Caddyfile", CADDY_SERVICE)
        self.assertIn("EnvironmentFile=-/etc/caddy/caddy.env", CADDY_SERVICE)
        self.assertIn("NoNewPrivileges=true", CADDY_SERVICE)
        self.assertIn("ProtectSystem=full", CADDY_SERVICE)
        self.assertIn("CAP_NET_BIND_SERVICE", CADDY_SERVICE)
        self.assertNotIn("CAP_NET_ADMIN", CADDY_SERVICE)
        self.assertNotIn("--environ", CADDY_SERVICE)
        self.assertIn("enabled: true", CADDY_TASKS)
        self.assertIn("systemctl\n      - is-enabled", CADDY_TASKS)
        self.assertNotIn("state: started", CADDY_TASKS)
        self.assertNotIn("state: restarted", CADDY_TASKS)
        self.assertNotIn("src: Caddyfile.j2", CADDY_TASKS)
        self.assertNotIn("caddy_azure", CADDY_TASKS)
        self.assertNotIn("CaddyAzure", DEPLOY)
        self.assertFalse(
            (ROOT / "ansible" / "templates" / "Caddyfile.j2").exists()
        )

    def test_models_install_into_the_imago_model_root(self):
        self.assertIn("imago_model_root: /data/ComfyUI/models", PLAYBOOK)
        self.assertIn('path: "{{ imago_model_root }}"', MODEL_TASKS)

    def test_hub_urls_keep_upstream_paths_not_local_names(self):
        # Local destinations use the "<slug>__<variant>" layout, which upstream
        # repositories do not. A Hub URL ending in such a destination means a
        # rename rewrote the download path as well, and the pinned URL 404s.
        entries = re.findall(
            r"url:(?:[ \t]*>-)?\s+(\S+)\s+destination:[ \t]*([^\n]+)",
            MODEL_MANIFEST,
        )
        catalog_files = MODEL_MANIFEST.count("\n    source: lora-catalog/")
        self.assertEqual(
            len(entries),
            MODEL_MANIFEST.count("\n    destination: ") - catalog_files,
        )
        renamed = [
            url
            for url, destination in entries
            if "huggingface.co/" in url
            and "__" in destination.strip().rsplit("/", 1)[-1]
            and url.endswith("/" + destination.strip())
        ]
        self.assertEqual(renamed, [])

    def test_imago_source_tracks_remote_default_and_installer_runs_last(self):
        self.assertIn(
            'IMAGO_SERVICE_USER: "{{ worker_admin_user }}"', IMAGO_TASKS
        )
        self.assertIn("IMAGO_SERVICE_USER:-", IMAGO_INSTALLER)
        self.assertIn(
            "imago_repository: https://github.com/huangyingting/imago.git",
            PLAYBOOK,
        )
        self.assertIn("imago_source_path: /data/imago/runtime/source", PLAYBOOK)
        self.assertIn('repo: "{{ imago_repository }}"', IMAGO_TASKS)
        self.assertIn('dest: "{{ imago_source_path }}"', IMAGO_TASKS)
        self.assertIn("update: true", IMAGO_TASKS)
        self.assertIn("force: false", IMAGO_TASKS)
        self.assertIn("remote\n      - set-head\n      - origin", IMAGO_TASKS)
        self.assertIn("rev-parse\n      - origin/HEAD", IMAGO_TASKS)
        self.assertIn("imago_local_revision.stdout", IMAGO_TASKS)
        self.assertIn("imago_remote_revision.stdout", IMAGO_TASKS)
        self.assertNotRegex(IMAGO_TASKS, r"(?m)^\s+version:")
        self.assertIn("install-imago-service.sh", IMAGO_TASKS)
        self.assertNotIn(b"\r", IMAGO_INSTALLER_PATH.read_bytes())
        # The installer reads the uv pin from app/pyproject.toml itself.
        self.assertNotIn("UV_VERSION", IMAGO_TASKS)
        self.assertNotIn("uv_version", PLAYBOOK)
        self.assertIn("imago.service", IMAGO_TASKS)
        self.assertIn('SERVICE_NAME="imago"', IMAGO_INSTALLER)
        self.assertIn(
            'systemctl enable --now "${SERVICE_NAME}.service"',
            IMAGO_INSTALLER,
        )


if __name__ == "__main__":
    unittest.main()
