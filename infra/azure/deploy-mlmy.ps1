[CmdletBinding()]
param(
    [System.Security.SecureString]$CivitaiToken,

    [switch]$AllowExistingRaidFormat,

    [switch]$SkipModelDownloads,

    [switch]$SkipHuggingFaceModels,

    [switch]$ModelDownloadsOnly,

    [switch]$SkipGuestConfiguration
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not $SkipGuestConfiguration -and -not $SkipModelDownloads -and (
    $null -eq $CivitaiToken -or $CivitaiToken.Length -eq 0
)) {
    $CivitaiToken = Read-Host 'Civitai API token' -AsSecureString
}

$deploymentParameters = @{
    SubscriptionId = 'b99b5b7c-8c21-4203-863a-84cce54de7c0'
    ResourceGroup = 'MLMY'
    Location = 'malaysiawest'
    VmName = 'MLMY'
    VmSize = 'Standard_NC40ads_H100_v5'
    VmPriority = 'Spot'
    DataDiskSizeGB = 128
    DataDiskStorageAccountType = 'StandardSSD_LRS'
    AdminUsername = 'azadmin'
    VmTags = @{
        Region = 'MalaysiaWest'
        Workload = 'Imago'
    }
    SshPublicKeyFile = 'C:\Tools\aiml.pub'
    SshPrivateKeyFile = 'C:\Tools\aiml.pem'
    SshSourceAddressPrefix = '0.0.0.0/0'
    AllowExistingRaidFormat = $AllowExistingRaidFormat
    SkipModelDownloads = $SkipModelDownloads
    SkipHuggingFaceModels = $SkipHuggingFaceModels
    GuestConfigurationTags = if ($ModelDownloadsOnly) {
        @('models')
    }
    else {
        @()
    }
    SkipGuestConfiguration = $SkipGuestConfiguration
}

if ($null -ne $CivitaiToken -and $CivitaiToken.Length -gt 0) {
    $deploymentParameters.CivitaiToken = $CivitaiToken
}

& (Join-Path $PSScriptRoot 'deploy.ps1') @deploymentParameters
