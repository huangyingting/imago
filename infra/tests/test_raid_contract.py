"""Regression checks for the Azure worker RAID contract."""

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
COMFYUI_TASKS = (ROOT / "ansible" / "tasks" / "comfyui.yml").read_text()
CADDY_TASKS = (ROOT / "ansible" / "tasks" / "caddy.yml").read_text()
CADDY_SERVICE = (
    ROOT / "ansible" / "templates" / "caddy.service.j2"
).read_text()
COMFY_SERVICE_TASKS = (
    ROOT / "ansible" / "tasks" / "comfy-service.yml"
).read_text()
COMFY_SERVICE = (
    ROOT / "ansible" / "templates" / "comfy.service.j2"
).read_text()
IMAGO_TASKS = (
    ROOT / "ansible" / "tasks" / "imago.yml"
).read_text()
IMAGO_INSTALLER_PATH = (
    ROOT.parent / "app" / "deploy" / "install-imago-service.sh"
)
IMAGO_INSTALLER = IMAGO_INSTALLER_PATH.read_text()
CUSTOM_NODE_TASKS = (
    ROOT / "ansible" / "tasks" / "custom-nodes.yml"
).read_text()
CUSTOM_NODE_INSTALL_TASKS = (
    ROOT / "ansible" / "tasks" / "install-custom-node.yml"
).read_text()
CUSTOM_NODE_MANIFEST = (ROOT / "custom-nodes.yml").read_text()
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
LORA_COLLECTION_PATHS = tuple(
    ROOT / "lora-catalog" / directory / ".imago-collection.json"
    for directory in (
        "krea2/characters",
        "krea2/human-controls",
        "krea2/image-controls",
        "krea2/independent-characters",
        "krea2/styles",
        "moss_image/human-controls",
        "moss_image/styles",
    )
)
LORA_METADATA_PATHS = tuple(
    ROOT / "lora-catalog" / directory / ".imago-metadata.json"
    for directory in (
        "krea2/characters",
        "krea2/human-controls",
        "krea2/image-controls",
        "krea2/independent-characters",
        "krea2/styles",
        "moss_image/human-controls",
        "moss_image/styles",
    )
)
LORA_EVALUATION_PATHS = tuple(
    ROOT / "lora-catalog" / directory / ".imago-evaluation.json"
    for directory in (
        "krea2/characters",
        "krea2/human-controls",
        "krea2/image-controls",
        "krea2/independent-characters",
        "krea2/styles",
    )
)
BICEP = (ROOT / "azure" / "main.bicep").read_text()
DEPLOY = (ROOT / "azure" / "deploy.ps1").read_text()
VM01_DEPLOY = (ROOT / "azure" / "deploy-vm01.ps1").read_text()
VM03_DEPLOY = (ROOT / "azure" / "deploy-vm03.ps1").read_text()
VM02_DEPLOY = (ROOT / "azure" / "deploy-vm02.ps1").read_text()
VM06_DEPLOY = (ROOT / "azure" / "deploy-vm06.ps1").read_text()
GITATTRIBUTES = (ROOT.parent / ".gitattributes").read_text()


class RaidContractTests(unittest.TestCase):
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

    def test_vm05_deployment_profile_pins_requested_disk_sizes(self):
        profile = (ROOT / "azure" / "deploy-vm05.ps1").read_text()
        for expected in (
            "[string]$SubscriptionId = '***REMOVED-SUBSCRIPTION***'",
            "SubscriptionId = $SubscriptionId",
            "ResourceGroup = 'VM05'",
            "Location = 'indonesiacentral'",
            "VmName = 'VM05'",
            "VmSize = 'Standard_NC40ads_H100_v5'",
            "VmPriority = 'Spot'",
            "DataDiskSizeGB = 256",
            "DataDiskStorageAccountType = 'StandardSSD_LRS'",
            "OsDiskSizeGB = 128",
            "AdminUsername = 'azureuser'",
            "SshSourceAddressPrefix = $SshSourceAddressPrefix",
            "SkipModelDownloads = $SkipModelDownloads",
        ):
            self.assertIn(expected, profile)

    def test_vm01_deployment_profile_pins_requested_infrastructure(self):
        expected_values = (
            "SubscriptionId = '***REMOVED-SUBSCRIPTION***'",
            "ResourceGroup = 'VM01'",
            "Location = 'indonesiacentral'",
            "VmName = 'VM01'",
            "VmSize = 'Standard_NC40ads_H100_v5'",
            "VmPriority = 'Spot'",
            "DataDiskSizeGB = 128",
            "DataDiskStorageAccountType = 'StandardSSD_LRS'",
            "AdminUsername = 'azureuser'",
            "SshPublicKeyFile = 'C:\\path\\to\\worker-key.pub'",
            "SshPrivateKeyFile = 'C:\\path\\to\\worker-key.pem'",
            "[string]$SshSourceAddressPrefix",
            "SshSourceAddressPrefix = $SshSourceAddressPrefix",
        )
        for expected_value in expected_values:
            self.assertIn(expected_value, VM01_DEPLOY)
        self.assertIn("Read-Host 'Civitai API token' -AsSecureString", VM01_DEPLOY)
        self.assertIn("Join-Path $PSScriptRoot 'deploy.ps1'", VM01_DEPLOY)
        self.assertIn("CostControl = 'Ignore'", VM01_DEPLOY)
        self.assertIn("SecurityControl = 'Ignore'", VM01_DEPLOY)

    def test_vm03_deployment_profile_pins_requested_infrastructure(self):
        expected_values = (
            "SubscriptionId = '***REMOVED-SUBSCRIPTION***'",
            "ResourceGroup = 'VM03'",
            "Location = 'southeastasia'",
            "VmName = 'VM03'",
            "VmSize = 'Standard_NC24ads_A100_v4'",
            "VmPriority = 'Spot'",
            "DataDiskSizeGB = 128",
            "DataDiskStorageAccountType = 'StandardSSD_LRS'",
            "AdminUsername = 'azureuser'",
            "SshPublicKeyFile = 'C:\\path\\to\\worker-key.pub'",
            "SshPrivateKeyFile = 'C:\\path\\to\\worker-key.pem'",
            "[string]$SshSourceAddressPrefix",
            "SshSourceAddressPrefix = $SshSourceAddressPrefix",
        )
        for expected_value in expected_values:
            self.assertIn(expected_value, VM03_DEPLOY)
        self.assertIn("Read-Host 'Civitai API token' -AsSecureString", VM03_DEPLOY)
        self.assertIn("Join-Path $PSScriptRoot 'deploy.ps1'", VM03_DEPLOY)
        self.assertIn("Region = 'SoutheastAsia'", VM03_DEPLOY)
        self.assertIn("Workload = 'Imago'", VM03_DEPLOY)
        self.assertNotIn("AvailabilityZone", VM03_DEPLOY)
        self.assertNotIn("0.0.0.0/0", VM03_DEPLOY)
        self.assertNotIn("0.0.0.0/0", VM01_DEPLOY)

    def test_vm02_deployment_profile_pins_requested_infrastructure(self):
        expected_values = (
            "SubscriptionId = '***REMOVED-SUBSCRIPTION***'",
            "ResourceGroup = 'VM02'",
            "Location = 'malaysiawest'",
            "VmName = 'VM02'",
            "VmSize = 'Standard_NC40ads_H100_v5'",
            "VmPriority = 'Spot'",
            "DataDiskSizeGB = 128",
            "DataDiskStorageAccountType = 'StandardSSD_LRS'",
            "AdminUsername = 'azureuser'",
            "SshPublicKeyFile = 'C:\\path\\to\\worker-key.pub'",
            "SshPrivateKeyFile = 'C:\\path\\to\\worker-key.pem'",
            "SshSourceAddressPrefix = '0.0.0.0/0'",
        )
        for expected_value in expected_values:
            self.assertIn(expected_value, VM02_DEPLOY)
        self.assertIn("Read-Host 'Civitai API token' -AsSecureString", VM02_DEPLOY)
        self.assertIn("Join-Path $PSScriptRoot 'deploy.ps1'", VM02_DEPLOY)
        self.assertIn("Region = 'MalaysiaWest'", VM02_DEPLOY)
        self.assertIn("Workload = 'Imago'", VM02_DEPLOY)
        self.assertNotIn("AvailabilityZone", VM02_DEPLOY)

    def test_vm06_deployment_profile_pins_requested_infrastructure(self):
        expected_values = (
            "SubscriptionId = '***REMOVED-SUBSCRIPTION***'",
            "ResourceGroup = 'VM06'",
            "Location = 'malaysiawest'",
            "VmName = 'VM06'",
            "VmSize = 'Standard_NC40ads_H100_v5'",
            "VmPriority = 'Spot'",
            "DataDiskSizeGB = 128",
            "DataDiskStorageAccountType = 'StandardSSD_LRS'",
            "AdminUsername = 'azureuser'",
            "SshPublicKeyFile = 'C:\\path\\to\\worker-key.pub'",
            "SshPrivateKeyFile = 'C:\\path\\to\\worker-key.pem'",
            "SshSourceAddressPrefix = '0.0.0.0/0'",
        )
        for expected_value in expected_values:
            self.assertIn(expected_value, VM06_DEPLOY)
        self.assertIn("Read-Host 'Civitai API token' -AsSecureString", VM06_DEPLOY)
        self.assertIn("Join-Path $PSScriptRoot 'deploy.ps1'", VM06_DEPLOY)
        self.assertIn("Region = 'MalaysiaWest'", VM06_DEPLOY)
        self.assertIn("Workload = 'Imago'", VM06_DEPLOY)
        self.assertNotIn("AvailabilityZone", VM06_DEPLOY)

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

    def test_ssh_uses_port_2222_at_guest_subnet_and_nic(self):
        self.assertIn("var sshPort = 2222", BICEP)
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
        self.assertIn("ansible_port = $sshPort", DEPLOY)

    def test_http_and_https_are_open_at_subnet_and_nic_but_8080_is_not(self):
        self.assertIn("var networkSecurityRules = [", BICEP)
        self.assertIn("name: 'AllowHttpFromInternet'", BICEP)
        self.assertIn("name: 'AllowHttpsFromInternet'", BICEP)
        self.assertIn("priority: 110", BICEP)
        self.assertIn("priority: 120", BICEP)
        self.assertIn("sourceAddressPrefix: 'Internet'", BICEP)
        self.assertIn("destinationPortRange: '80'", BICEP)
        self.assertIn("destinationPortRange: '443'", BICEP)
        self.assertNotIn("destinationPortRange: '8080'", BICEP)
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
        self.assertIn("[Alias('SkipRaidConfiguration')]", DEPLOY)
        self.assertIn("[switch]$SkipGuestConfiguration", DEPLOY)
        self.assertIn("[ValidateSet('azureuser')]", DEPLOY)
        self.assertIn("$outputs.publicIpAddress.value", DEPLOY)
        self.assertIn("raid_allow_create = $true", DEPLOY)
        self.assertIn(
            "raid_allow_format_existing = [bool]$AllowExistingRaidFormat",
            DEPLOY,
        )
        for profile in (VM01_DEPLOY, VM03_DEPLOY, VM02_DEPLOY, VM06_DEPLOY):
            self.assertIn("[switch]$AllowExistingRaidFormat", profile)
            self.assertIn(
                "AllowExistingRaidFormat = $AllowExistingRaidFormat",
                profile,
            )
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

    def test_playbook_orders_raid_comfyui_custom_nodes_and_models(self):
        imports = [
            "tasks/system.yml",
            "tasks/nvidia.yml",
            "tasks/raid.yml",
            "tasks/developer-tools.yml",
            "tasks/shell.yml",
            "tasks/caddy.yml",
            "tasks/comfyui.yml",
            "tasks/custom-nodes.yml",
            "tasks/models.yml",
            "tasks/comfy-service.yml",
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
            PLAYBOOK.index("tasks/comfyui.yml"),
        )
        self.assertLess(
            PLAYBOOK.index("tasks/comfyui.yml"),
            PLAYBOOK.index("tasks/custom-nodes.yml"),
        )
        self.assertLess(
            PLAYBOOK.index("tasks/custom-nodes.yml"),
            PLAYBOOK.index("tasks/models.yml"),
        )
        self.assertLess(
            PLAYBOOK.index("tasks/models.yml"),
            PLAYBOOK.index("tasks/comfy-service.yml"),
        )
        self.assertLess(
            PLAYBOOK.index("tasks/comfy-service.yml"),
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

    def test_comfyui_is_pinned_under_data_with_cuda_pytorch(self):
        self.assertIn("comfyui_path: /data/ComfyUI", PLAYBOOK)
        self.assertIn("Comfy-Org/ComfyUI.git", PLAYBOOK)
        self.assertIn(
            "comfyui_revision: 3345662d7ab15b79fad722a618152b8d3d4dc7a7",
            PLAYBOOK,
        )
        self.assertIn('version: "{{ comfyui_revision }}"', COMFYUI_TASKS)
        self.assertIn("update: true", COMFYUI_TASKS)
        self.assertIn("force: false", COMFYUI_TASKS)
        self.assertNotIn("origin/HEAD", COMFYUI_TASKS)
        self.assertIn("^[0-9a-f]{40}$", COMFYUI_TASKS)
        self.assertIn("comfyui_local_revision.stdout", COMFYUI_TASKS)
        self.assertIn("== comfyui_revision", COMFYUI_TASKS)
        self.assertIn('virtualenv: "{{ comfyui_path }}/.venv"', COMFYUI_TASKS)
        self.assertIn('requirements: "{{ comfyui_path }}/requirements.txt"', COMFYUI_TASKS)
        self.assertIn('dest: "{{ comfyui_path }}/run.sh"', COMFYUI_TASKS)
        self.assertIn("source .venv/bin/activate", COMFYUI_TASKS)
        self.assertIn(
            "exec python main.py --listen 127.0.0.1 --port 8080", COMFYUI_TASKS
        )
        self.assertNotIn("python main.py --listen --port 8080", COMFYUI_TASKS)
        self.assertIn("mode: '0755'", COMFYUI_TASKS)
        self.assertIn("https://download.pytorch.org/whl/cu130", COMFYUI_TASKS)
        self.assertIn("torch.cuda.is_available()", COMFYUI_TASKS)

    def test_custom_node_manifest_tracks_requested_repositories(self):
        requested_repositories = (
            "Suzie1/ComfyUI_Comfyroll_CustomNodes",
            "ltdrdata/ComfyUI-Impact-Subpack",
            "rgthree/rgthree-comfy",
            "kijai/ComfyUI-KJNodes",
            "chrisgoringe/cg-use-everywhere",
            "cubiq/ComfyUI_essentials",
            "sooxt98/comfyui_longcat_image",
            "ssitu/ComfyUI_UltimateSDUpscale",
            "lrzjason/Comfyui-LatentUtils",
            "nkchocoai/ComfyUI-SaveImageWithMetaData",
            "erosDiffusion/ComfyUI-EulerDiscreteScheduler",
            "alexopus/ComfyUI-Image-Saver",
            "ai-joe-git/ComfyUI-Simple-Prompt-Batcher",
            "numz/ComfyUI-SeedVR2_VideoUpscaler",
            "ltdrdata/was-node-suite-comfyui",
            "martin-rizzo/ComfyUI-ZImagePowerNodes",
            "BigStationW/ComfyUi-ConditioningNoiseInjection",
            "ltdrdata/ComfyUI-Impact-Pack",
            "harukimix/KreaSeedVarianceEnhancer",
            "ClownsharkBatwing/RES4LYF",
        )
        requested_destinations = (
            "ComfyUI_Comfyroll_CustomNodes",
            "ComfyUI-Impact-Subpack",
            "rgthree-comfy",
            "ComfyUI-KJNodes",
            "cg-use-everywhere",
            "ComfyUI_essentials",
            "comfyui_longcat_image",
            "ComfyUI_UltimateSDUpscale",
            "Comfyui-LatentUtils",
            "ComfyUI-SaveImageWithMetaData",
            "ComfyUI-EulerDiscreteScheduler",
            "ComfyUI-Image-Saver",
            "ComfyUI-Simple-Prompt-Batcher",
            "ComfyUI-SeedVR2_VideoUpscaler",
            "was-node-suite-comfyui",
            "ComfyUI-ZImagePowerNodes",
            "ComfyUi-ConditioningNoiseInjection",
            "ComfyUI-Impact-Pack",
            "KreaSeedVarianceEnhancer",
            "RES4LYF",
        )
        for repository in requested_repositories:
            self.assertIn(f"repository: https://github.com/{repository}", CUSTOM_NODE_MANIFEST)
        for destination in requested_destinations:
            self.assertIn(f"destination: {destination}", CUSTOM_NODE_MANIFEST)
        revisions = re.findall(
            r"(?m)^    revision: ([0-9a-f]{40})$",
            CUSTOM_NODE_MANIFEST,
        )
        self.assertEqual(len(revisions), 20)
        self.assertEqual(len(set(revisions)), 20)
        self.assertNotIn("VibeVoice-ComfyUI", CUSTOM_NODE_MANIFEST)
        self.assertNotIn("vibevoice", MODEL_MANIFEST)
        self.assertIn(
            'path: "{{ comfyui_path }}/custom_nodes/VibeVoice-ComfyUI"',
            CUSTOM_NODE_TASKS,
        )
        self.assertIn(
            'path: "{{ imago_model_root }}/vibevoice"',
            CUSTOM_NODE_TASKS,
        )

    def test_custom_nodes_are_cloned_recursively_and_verified(self):
        self.assertIn(
            "ansible.builtin.include_tasks: install-custom-node.yml",
            CUSTOM_NODE_TASKS,
        )
        self.assertIn("ansible.builtin.git:", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("force: false", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("update: true", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("recursive: true", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("track_submodules: false", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("retries: 3", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("until: custom_node_checkout is succeeded", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("remote\n      - get-url\n      - origin", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("rev-parse\n      - HEAD", CUSTOM_NODE_INSTALL_TASKS)
        self.assertNotIn("origin/HEAD", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("custom_node.revision", CUSTOM_NODE_TASKS)
        self.assertIn(
            'version: "{{ custom_node.revision }}"',
            CUSTOM_NODE_INSTALL_TASKS,
        )
        self.assertIn(
            'become_user: "{{ worker_admin_user }}"', CUSTOM_NODE_INSTALL_TASKS
        )
        self.assertIn("Inspect custom node requirements", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("ansible.builtin.pip:", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("/requirements.txt", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn('virtualenv: "{{ comfyui_path }}/.venv"', CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("custom_node_requirements.stat.isreg", CUSTOM_NODE_INSTALL_TASKS)
        self.assertNotIn("{{ custom_node.destination }}/.venv", CUSTOM_NODE_INSTALL_TASKS)
        self.assertIn("Verify the combined ComfyUI Python environment", CUSTOM_NODE_TASKS)
        self.assertIn("- check", CUSTOM_NODE_TASKS)

    def test_optional_kernels_are_constrained_before_dependency_validation(self):
        self.assertIn("pip\n      - show\n      - kernels", CUSTOM_NODE_TASKS)
        self.assertIn("failed_when: comfyui_kernels_package.rc not in [0, 1]", CUSTOM_NODE_TASKS)
        self.assertIn("name: kernels==0.9.0", CUSTOM_NODE_TASKS)
        self.assertIn("when: comfyui_kernels_package.rc == 0", CUSTOM_NODE_TASKS)
        self.assertIn("when: comfyui_kernels_constraint.changed", CUSTOM_NODE_TASKS)
        self.assertLess(
            CUSTOM_NODE_TASKS.index("name: kernels==0.9.0"),
            CUSTOM_NODE_TASKS.index("Verify the combined ComfyUI Python environment"),
        )

    def test_custom_node_submodules_ignore_only_untracked_runtime_artifacts(self):
        self.assertEqual(
            CUSTOM_NODE_INSTALL_TASKS.count('"submodule.$name.ignore" untracked'),
            2,
        )
        checkout_task = 'name: "Check out custom node | {{ custom_node.name }}"'
        first_ignore = CUSTOM_NODE_INSTALL_TASKS.find(
            '"submodule.$name.ignore" untracked'
        )
        second_ignore = CUSTOM_NODE_INSTALL_TASKS.rfind(
            '"submodule.$name.ignore" untracked'
        )
        self.assertLess(first_ignore, CUSTOM_NODE_INSTALL_TASKS.index(checkout_task))
        self.assertGreater(second_ignore, CUSTOM_NODE_INSTALL_TASKS.index(checkout_task))
        self.assertNotIn('"submodule.$name.ignore" all', CUSTOM_NODE_INSTALL_TASKS)

    def test_model_manifest_pins_requested_assets_and_integrity(self):
        requested_destinations = (
            "diffusion_models/krea2/krea2-moody-mix__v5.0-bf16.safetensors",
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
            "SEEDVR2/seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors",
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
            "loras/krea2/styles/ray-surreal__v1.2.0.safetensors",
            "loras/krea2/styles/ray-niji__v1.1.0.safetensors",
            "loras/krea2/styles/ray-lotus-blossoms__v1.0.0.safetensors",
            "loras/krea2/styles/ray-cinematic-film__v1.0.0.safetensors",
            "loras/krea2/styles/ray-fujifilm__v1.0.0.safetensors",
            "loras/krea2/styles/cinematic-photography__v3.0.0.safetensors",
            "loras/krea2/styles/redbook-portrait__v2.0.0.safetensors",
            "loras/krea2/styles/kreakult__v2.0.0.safetensors",
            "loras/krea2/styles/kreapinup__v1.0.0.safetensors",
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
        self.assertNotIn("qwen3VL4BAbliteratedComfyui_v10.safetensors", MODEL_MANIFEST)
        self.assertIn("models/3152227?fileId=3032933", MODEL_MANIFEST)
        self.assertIn("models/3125499?fileId=3005951", MODEL_MANIFEST)
        self.assertIn("models/3069190?fileId=2947960", MODEL_MANIFEST)
        self.assertIn("models/3339723?fileId=3226331", MODEL_MANIFEST)
        self.assertIn("models/3226673?fileId=3108840", MODEL_MANIFEST)
        self.assertIn("models/3327891?fileId=3213802", MODEL_MANIFEST)
        self.assertIn("models/3275031?fileId=3159041", MODEL_MANIFEST)
        self.assertIn("models/3262829?fileId=3146277", MODEL_MANIFEST)
        self.assertIn("models/3218117?fileId=3099944", MODEL_MANIFEST)
        self.assertIn("models/3166887?fileId=3047319", MODEL_MANIFEST)
        self.assertIn("models/3159194?fileId=3039784", MODEL_MANIFEST)
        self.assertIn("models/3298760?fileId=3183633", MODEL_MANIFEST)
        self.assertIn("models/3274012?fileId=3157953", MODEL_MANIFEST)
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
        self.assertIn("size_bytes: 228587720", MODEL_MANIFEST)
        self.assertIn(
            "40edae3e5d23bd5a7cca38bfcf6780105b768580dbe3fde8babad9831e032f0e",
            MODEL_MANIFEST,
        )
        self.assertIn("size_bytes: 469292920", MODEL_MANIFEST)
        self.assertIn(
            "690e5c961f30924cb3ef2224259caa9ee7aa6c0b57185141bb7085e53f979158",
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
            'loop: "{{ comfyui_model_assets + comfyui_lora_assets }}"',
            MODEL_TASKS,
        )
        self.assertNotIn("model-blueprint.yml", PLAYBOOK)
        self.assertIn("| unique", MODEL_TASKS)
        self.assertIn(
            "comfyui_obsolete_lora_directories is sequence",
            MODEL_TASKS,
        )
        self.assertIn(
            "obsolete_lora_directory is match"
            "('^loras/[A-Za-z0-9._-]+$')",
            MODEL_TASKS,
        )
        self.assertIn(
            "Remove superseded LoRA collection directories",
            IMAGO_TASKS,
        )
        self.assertLess(
            IMAGO_TASKS.index(
                "Install and start imago with its application-owned installer"
            ),
            IMAGO_TASKS.index(
                "Remove superseded LoRA collection directories"
            ),
        )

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
        self.assertIn("comfyui_lora_catalog_files is sequence", MODEL_TASKS)
        self.assertIn(
            "Install verified LoRA catalog files",
            MODEL_TASKS,
        )
        self.assertIn(
            "!= '.imago-evaluation.json'",
            MODEL_TASKS,
        )
        self.assertLess(
            MODEL_TASKS.index("Install pinned ComfyUI model assets"),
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

        self.assertEqual(
            set(collections),
            {
                "krea2/characters",
                "krea2/human-controls",
                "krea2/image-controls",
                "krea2/independent-characters",
                "krea2/styles",
                "moss_image/human-controls",
                "moss_image/styles",
            },
        )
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
        self.assertEqual(len(collection["items"]), 36)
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
        cinematic = next(
            item
            for item in collection["items"]
            if item["id"] == "cinematic-photography"
        )
        self.assertFalse(cinematic["sensitive"])
        self.assertEqual(cinematic["default_strength"], 0.8)
        self.assertEqual(cinematic["recommended_min_strength"], 0.6)
        self.assertEqual(cinematic["recommended_max_strength"], 0.8)
        cinematic_source = next(
            item
            for item in metadata["items"]
            if item["id"] == "cinematic-photography"
        )
        self.assertEqual(cinematic_source["trigger_policy"], "required_one")
        self.assertEqual(cinematic_source["trigger_words"], ["c1n3m4t1c"])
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
        frosted = next(
            item for item in collection["items"] if item["id"] == "frosted-gothic"
        )
        self.assertTrue(frosted["sensitive"])
        self.assertEqual(frosted["default_strength"], 0.2)
        self.assertEqual(frosted["recommended_min_strength"], 0.2)
        self.assertEqual(frosted["recommended_max_strength"], 0.4)
        frosted_source = next(
            item for item in metadata["items"] if item["id"] == "frosted-gothic"
        )
        self.assertEqual(frosted_source["trigger_policy"], "required_one")
        self.assertEqual(frosted_source["trigger_words"], ["Frosted"])
        self.assertIn("forbids derivatives", frosted_source["guidance"])
        self.assertIn(
            frosted_source["source"]["sha256"],
            MODEL_MANIFEST,
        )
        dunhuang = next(
            item for item in collection["items"] if item["id"] == "dunhuang-murals"
        )
        self.assertFalse(dunhuang["sensitive"])
        self.assertEqual(dunhuang["default_strength"], 0.68)
        self.assertEqual(dunhuang["recommended_min_strength"], 0.38)
        self.assertEqual(dunhuang["recommended_max_strength"], 1)
        dunhuang_source = next(
            item for item in metadata["items"] if item["id"] == "dunhuang-murals"
        )
        self.assertEqual(dunhuang_source["trigger_words"], [])
        self.assertNotIn("trigger_policy", dunhuang_source)
        self.assertIn("learning and testing only", dunhuang_source["guidance"])
        self.assertIn(
            dunhuang_source["source"]["sha256"],
            MODEL_MANIFEST,
        )
        item = next(
            item for item in collection["items"] if item["id"] == "kreakult"
        )
        self.assertEqual(item["id"], "kreakult")
        self.assertTrue(item["sensitive"])
        self.assertEqual(item["default_strength"], 0.3)
        self.assertEqual(item["recommended_max_strength"], 0.3)
        source = next(
            item for item in metadata["items"] if item["id"] == "kreakult"
        )
        self.assertEqual(source["id"], "kreakult")
        self.assertEqual(source["trigger_policy"], "required_one")
        self.assertEqual(source["trigger_words"], ["Bradhamel art style"])
        self.assertIn(source["source"]["sha256"], MODEL_MANIFEST)
        self.assertIn("permission separately confirmed", source["guidance"])
        pinup = next(
            item for item in collection["items"] if item["id"] == "kreapinup"
        )
        self.assertTrue(pinup["sensitive"])
        self.assertEqual(pinup["default_strength"], 0.75)
        self.assertEqual(pinup["recommended_max_strength"], 0.75)
        pinup_source = next(
            item for item in metadata["items"] if item["id"] == "kreapinup"
        )
        self.assertEqual(pinup_source["trigger_policy"], "required_one")
        self.assertEqual(
            pinup_source["trigger_words"],
            ["Bradhamel art style"],
        )
        self.assertIn("clothing removal", pinup_source["guidance"])
        self.assertIn(
            "permission separately confirmed",
            pinup_source["guidance"],
        )
        self.assertIn(pinup_source["source"]["sha256"], MODEL_MANIFEST)
        self.assertIn(
            "lora-catalog/krea2/styles/.imago-collection.json",
            MODEL_MANIFEST,
        )
        self.assertIn(
            "lora-catalog/krea2/styles/.imago-metadata.json",
            MODEL_MANIFEST,
        )
        self.assertNotIn(
            "destination: loras/authorized-styles",
            MODEL_MANIFEST,
        )
        self.assertNotIn(
            "source: lora-catalog/authorized-styles",
            MODEL_MANIFEST,
        )
        self.assertIn(
            "comfyui_obsolete_lora_directories:\n"
            "  - loras/authorized-styles",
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
            "yfg-fwshn": (0.7, ["YFG-Fwshn"]),
            "cyberpunk-krea2": (0.7, []),
            "gemlight-beyond-the-veil": (0.7, ["m1V8"]),
            "gemlight-aurelia-mirage": (0.8, ["m1V8"]),
            "gemlight-emerald-reverie": (0.8, ["m1V8"]),
            "gemlight-opaldream": (0.8, []),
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

        self.assertEqual(len(sources), 36)
        for source in sources.values():
            self.assertTrue(source["guidance"])
            self.assertTrue(
                source["translations"]["zh-CN"]["guidance"]
            )

        expected_capabilities = {
            "atmospheric-photography": "visible sun shafts",
            "v0id": "lighting effect",
            "krea2-midjourney": "aluminum robot",
            "candid": "spontaneous action",
            "kreakult": "non-human ruins",
            "gemlight-beyond-the-veil": "black organic/root architecture",
            "gemlight-aurelia-mirage": "monumental glass orbs",
            "gemlight-emerald-reverie": "recommended Gemlight default",
            "gemlight-opaldream": "bright aquatic opal",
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
            "d2r-cinematic": (
                "d2r-cinematic__v1.0.0.safetensors", 0.6, (0.6, 1),
                ["d2r style, cinematic game preview footage, CGI render, film grade crushed shadows and warm clipped highlights, sharp foreground occlusion, readable edges"],
                "c0f3cf914b1c056a9e45179723abf556588e18a4ab4476aac7d6684e8647076d",
            ),
            "poppet": (
                "poppet__v1.0.0.safetensors", 0.8, (0.8, 1),
                ["winx, poppet, stylized 3d render"],
                "5a47f1e5b411eccdbd69dced0cc2e4b2c1fe0ca413484b2a359f9b0275094497",
            ),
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
        for rejected in ("leena", "nikki", "zjourney"):
            self.assertNotIn(rejected, items)
            self.assertNotIn(rejected, sources)
        self.assertIn("clothed human subjects only", sources["poppet"]["guidance"])
        self.assertIn("Credit the creator", sources["filament-art"]["guidance"])
        self.assertIn("Credit the creator", sources["timboris"]["guidance"])
        self.assertTrue(items["wanimal-style"]["sensitive"])
        self.assertIn(
            "adult/nude-art bias",
            sources["wanimal-style"]["guidance"],
        )
        self.assertNotIn("style_reference", items["poppet"]["compatibility"])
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
            "krea2/human-controls": ("human-controls", 27),
            "krea2/image-controls": ("image-controls", 7),
            "krea2/independent-characters": ("independent-characters", 0),
            "krea2/styles": ("styles", 27),
        }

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
            'loop: "{{ comfyui_lora_catalog_files }}"',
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
        self.assertIn("[switch]$SkipHuggingFaceModels", VM06_DEPLOY)
        self.assertIn(
            "SkipHuggingFaceModels = $SkipHuggingFaceModels",
            VM06_DEPLOY,
        )
        self.assertIn("[switch]$ModelDownloadsOnly", VM06_DEPLOY)
        self.assertIn("GuestConfigurationTags = if ($ModelDownloadsOnly)", VM06_DEPLOY)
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

    def test_comfy_service_is_hardened_disabled_by_default_and_loopback_only(self):
        self.assertIn(
            "dest: /etc/systemd/system/comfy.service", COMFY_SERVICE_TASKS
        )
        self.assertIn("name: comfy.service", COMFY_SERVICE_TASKS)
        self.assertIn("comfyui_service_enabled: false", PLAYBOOK)
        self.assertIn("enabled: \"{{ comfyui_service_enabled | default(false) | bool }}\"", COMFY_SERVICE_TASKS)
        self.assertIn("state: \"{{ 'started' if (comfyui_service_enabled | default(false) | bool) else 'stopped' }}\"", COMFY_SERVICE_TASKS)
        self.assertIn("when: comfyui_service_enabled | default(false) | bool", COMFY_SERVICE_TASKS)
        self.assertIn("when: not (comfyui_service_enabled | default(false) | bool)", COMFY_SERVICE_TASKS)
        self.assertIn("UnitFileState=disabled", COMFY_SERVICE_TASKS)
        self.assertIn("ActiveState=inactive", COMFY_SERVICE_TASKS)
        self.assertIn("notify: Restart ComfyUI", COMFY_SERVICE_TASKS)
        self.assertIn("ansible.builtin.meta: flush_handlers", COMFY_SERVICE_TASKS)
        self.assertIn("Disable an existing ComfyUI service before runtime updates", COMFYUI_TASKS)
        self.assertIn("comfy_existing_unit.stat.exists", COMFYUI_TASKS)
        self.assertLess(
            COMFYUI_TASKS.index("Disable an existing ComfyUI service before runtime updates"),
            COMFYUI_TASKS.index("Check out the reviewed ComfyUI revision"),
        )
        self.assertIn("comfyui_restart_marker_path", COMFYUI_TASKS)
        self.assertIn("comfyui_restart_marker_path", CUSTOM_NODE_TASKS)
        self.assertIn("comfyui_restart_marker_path", COMFY_SERVICE_TASKS)
        self.assertIn(
            ".comfyui-provisioning-restart-required", PLAYBOOK
        )
        self.assertIn("comfyui_restart_required: true", COMFYUI_TASKS)
        self.assertLess(
            COMFYUI_TASKS.index("Verify ComfyUI can use CUDA"),
            COMFYUI_TASKS.index("Record a validated ComfyUI runtime change"),
        )
        self.assertLess(
            COMFYUI_TASKS.index(
                "Protect ComfyUI restart intent before runtime updates"
            ),
            COMFYUI_TASKS.index("Check out the reviewed ComfyUI revision"),
        )
        self.assertLess(
            CUSTOM_NODE_TASKS.index(
                "Protect ComfyUI restart intent before custom-node updates"
            ),
            CUSTOM_NODE_TASKS.index(
                "Update ComfyUI custom-node repositories"
            ),
        )
        self.assertLess(
            CUSTOM_NODE_TASKS.index(
                "Update ComfyUI custom-node repositories"
            ),
            CUSTOM_NODE_TASKS.index(
                "Verify the combined ComfyUI Python environment"
            ),
        )
        self.assertLess(
            COMFY_SERVICE_TASKS.index(
                "Protect ComfyUI restart intent before unit updates"
            ),
            COMFY_SERVICE_TASKS.index(
                "Install the ComfyUI systemd service"
            ),
        )
        self.assertIn(
            "comfyui_restart_required: true", CUSTOM_NODE_INSTALL_TASKS
        )
        self.assertIn("notify: Restart ComfyUI", CUSTOM_NODE_TASKS)
        self.assertIn("name: Restart ComfyUI", PLAYBOOK)
        self.assertIn("enabled: \"{{ comfyui_service_enabled | default(false) | bool }}\"", PLAYBOOK)
        self.assertIn("state: \"{{ 'restarted' if (comfyui_service_enabled | default(false) | bool) else 'stopped' }}\"", PLAYBOOK)
        self.assertIn("notify: Clear ComfyUI restart request", PLAYBOOK)
        self.assertIn("name: Clear ComfyUI restart request", PLAYBOOK)
        self.assertIn("host: 127.0.0.1", COMFY_SERVICE_TASKS)
        self.assertIn("port: 8080", COMFY_SERVICE_TASKS)
        self.assertIn("User={{ worker_admin_user }}", COMFY_SERVICE)
        self.assertIn("Group={{ worker_admin_group }}", COMFY_SERVICE)
        self.assertIn("Environment=HOME={{ comfyui_path }}", COMFY_SERVICE)
        self.assertIn("After=cloud-init.service data.mount", COMFY_SERVICE)
        self.assertIn("ExecStart={{ comfyui_path }}/run.sh", COMFY_SERVICE)
        self.assertIn("Restart=on-failure", COMFY_SERVICE)
        self.assertIn("NoNewPrivileges=true", COMFY_SERVICE)
        self.assertIn("ProtectSystem=strict", COMFY_SERVICE)
        self.assertIn("imago_model_root", COMFY_SERVICE)

    def test_imago_source_tracks_remote_default_and_installer_runs_last(self):
        self.assertIn("worker_admin_user == 'azureuser'", IMAGO_TASKS)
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
        self.assertIn(
            'UV_VERSION: "{{ imago_uv_version }}"', IMAGO_TASKS
        )
        self.assertIn(
            'UV_INSTALLER_SHA256: "{{ imago_uv_installer_sha256 }}"',
            IMAGO_TASKS,
        )
        self.assertIn(
            "a7e3924ea1cd06bf1518c577d635c624ae2e2db030e0fc8ff8cf426224384e17",
            PLAYBOOK,
        )
        self.assertIn("imago.service", IMAGO_TASKS)
        self.assertIn('SERVICE_NAME="imago"', IMAGO_INSTALLER)
        self.assertIn(
            'systemctl enable --now "${SERVICE_NAME}.service"',
            IMAGO_INSTALLER,
        )


if __name__ == "__main__":
    unittest.main()
