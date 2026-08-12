# Worker tasks

Keep the implementation flat until reuse justifies Ansible roles. The main
playbook will import these task files in order:

- `raid.yml`
- `comfyui.yml`
- `models.yml`
- `krea2.yml`
- `verify.yml`

RAID tasks must identify Azure data disks by stable LUN paths, refuse unknown
existing data, and require an explicit opt-in before first-time destructive
initialization.