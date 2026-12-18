[CmdletBinding()]
param(
    [string]$SubscriptionId = 'cdd0385c-93ee-45bb-9792-79dd00793511',

    [Parameter(Mandatory)]
    [string]$SshSourceAddressPrefix,

    [string]$SshPublicKeyFile = 'C:\Tools\aiml.pub',

    [string]$SshPrivateKeyFile = 'C:\Tools\aiml.pem',

    [System.Security.SecureString]$CivitaiToken,

    [System.Security.SecureString]$HuggingFaceToken,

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

if (-not $SkipGuestConfiguration -and -not $SkipModelDownloads -and
    -not $SkipHuggingFaceModels -and (
        $null -eq $HuggingFaceToken -or $HuggingFaceToken.Length -eq 0
    )
) {
    $HuggingFaceToken = Read-Host 'Hugging Face read token' -AsSecureString
}

$deploymentParameters = @{
    SubscriptionId = $SubscriptionId
    ResourceGroup = 'MLID'
    Location = 'indonesiacentral'
    VmName = 'MLID'
    VmSize = 'Standard_NC40ads_H100_v5'
    VmPriority = 'Spot'
    DataDiskSizeGB = 256
    DataDiskStorageAccountType = 'StandardSSD_LRS'
    OsDiskSizeGB = 128
    AdminUsername = 'azadmin'
    VmTags = @{
        Region = 'IndonesiaCentral'
        Workload = 'Imago'
    }
    SshPublicKeyFile = $SshPublicKeyFile
    SshPrivateKeyFile = $SshPrivateKeyFile
    SshSourceAddressPrefix = $SshSourceAddressPrefix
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
if ($null -ne $HuggingFaceToken -and $HuggingFaceToken.Length -gt 0) {
    $deploymentParameters.HuggingFaceToken = $HuggingFaceToken
}

& (Join-Path $PSScriptRoot 'deploy.ps1') @deploymentParameters
