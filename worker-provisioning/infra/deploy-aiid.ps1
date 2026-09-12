[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$SshSourceAddressPrefix,

    [System.Security.SecureString]$CivitaiToken,

    [switch]$AllowExistingRaidFormat,

    [switch]$SkipModelDownloads,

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
    SubscriptionId = '53ef29a8-a5e0-477c-81ca-e182a227f5fa'
    ResourceGroup = 'AIID'
    Location = 'indonesiacentral'
    VmName = 'AIID'
    VmSize = 'Standard_NC40ads_H100_v5'
    VmPriority = 'Spot'
    DataDiskSizeGB = 128
    DataDiskStorageAccountType = 'StandardSSD_LRS'
    AdminUsername = 'azadmin'
    VmTags = @{
        CostControl = 'Ignore'
        SecurityControl = 'Ignore'
    }
    SshPublicKeyFile = 'C:\Tools\aiml.pub'
    SshPrivateKeyFile = 'C:\Tools\aiml.pem'
    SshSourceAddressPrefix = $SshSourceAddressPrefix
    AllowExistingRaidFormat = $AllowExistingRaidFormat
    SkipModelDownloads = $SkipModelDownloads
    SkipGuestConfiguration = $SkipGuestConfiguration
}

if ($null -ne $CivitaiToken -and $CivitaiToken.Length -gt 0) {
    $deploymentParameters.CivitaiToken = $CivitaiToken
}

& (Join-Path $PSScriptRoot 'deploy.ps1') @deploymentParameters
