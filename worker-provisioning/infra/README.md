# Worker infrastructure

Azure Bicep for worker VMs belongs here. The first template should create only
Azure resources: VM, data disks, NIC/network settings, managed identity, and
Spot configuration where requested.

Guest configuration does not belong in Bicep. RAID, ComfyUI, models, and the
krea2 service are applied by Ansible after the VM is reachable.

`main.bicep` and `parameters.example.json` will be added when the worker VM,
disk, and networking inputs are defined. Local parameter values belong in the
ignored `parameters.local.json`.