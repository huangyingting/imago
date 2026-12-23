# Example worker profile for deploy.ps1. Copy it to hosts/<vm-name>.psd1
# (git-ignored) and replace every placeholder. From infra/azure:
#
#   $p = Import-PowerShellDataFile ./hosts/<vm-name>.psd1
#   ./deploy.ps1 @p -SshSourceAddressPrefix 203.0.113.10/32
#
# Values given on the command line are added to the splatted profile; keep
# SshSourceAddressPrefix out of the file when it changes per run. deploy.ps1
# prompts for the Civitai and Hugging Face tokens unless model downloads are
# skipped. Add -GuestConfigurationTags models for a model-only guest run.
@{
    SubscriptionId = '00000000-0000-0000-0000-000000000000'
    ResourceGroup = 'rg-imago-worker'
    Location = 'southeastasia'
    VmName = 'imago-worker'
    VmSize = 'Standard_NC24ads_A100_v4'
    VmPriority = 'Spot'
    DataDiskSizeGB = 128
    DataDiskStorageAccountType = 'StandardSSD_LRS'
    OsDiskSizeGB = 64
    AdminUsername = 'azureuser'
    SshPort = 2222
    VmTags = @{
        Workload = 'Imago'
    }
    SshPublicKeyFile = 'C:\path\to\worker-key.pub'
    SshPrivateKeyFile = 'C:\path\to\worker-key'
}
