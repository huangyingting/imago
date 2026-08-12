[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$')]
    [string]$SubscriptionId,

    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string]$ResourceGroup,

    [Parameter(Mandatory)]
    [ValidatePattern('^[a-z0-9]+$')]
    [string]$Location,

    [Parameter(Mandatory)]
    [ValidatePattern('^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,62}[a-zA-Z0-9])?$')]
    [string]$VmName,

    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string]$VmSize,

    [string]$AdminUsername = 'azureuser',

    [Parameter(Mandatory)]
    [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })]
    [string]$SshPublicKeyFile,

    [Parameter(Mandatory)]
    [ValidatePattern('^(?:[0-9]{1,3}\.){3}[0-9]{1,3}/(?:[0-9]|[12][0-9]|3[0-2])$')]
    [string]$SshSourceAddressPrefix
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Resolve-AzureCli {
    foreach ($name in @('az.cmd', 'az')) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -ne $command) {
            return [pscustomobject]@{
                Executable = $command.Source
                Prefix = @()
            }
        }
    }

    $bundledPython = 'C:\Program Files\Microsoft SDKs\Azure\CLI2\python.exe'
    if (Test-Path -LiteralPath $bundledPython -PathType Leaf) {
        return [pscustomobject]@{
            Executable = $bundledPython
            Prefix = @('-IBm', 'azure.cli')
        }
    }

    throw 'Azure CLI was not found.'
}

function Invoke-AzureCli {
    param(
        [Parameter(Mandatory)]
        [string[]]$Arguments
    )

    $allArguments = @($script:AzureCli.Prefix) + $Arguments
    & $script:AzureCli.Executable @allArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Azure CLI failed with exit code ${LASTEXITCODE}: $($Arguments -join ' ')"
    }
}

$script:AzureCli = Resolve-AzureCli
$templateFile = Join-Path $PSScriptRoot 'main.bicep'
$sshPublicKey = (Get-Content -LiteralPath $SshPublicKeyFile -Raw).Trim()

if ($sshPublicKey -notmatch '^ssh-(?:ed25519|rsa)\s+') {
    throw 'SshPublicKeyFile must contain an OpenSSH Ed25519 or RSA public key.'
}

Invoke-AzureCli -Arguments @(
    'account', 'set',
    '--subscription', $SubscriptionId,
    '--only-show-errors'
)

Invoke-AzureCli -Arguments @(
    'group', 'create',
    '--name', $ResourceGroup,
    '--location', $Location,
    '--output', 'none',
    '--only-show-errors'
)

Invoke-AzureCli -Arguments @(
    'deployment', 'group', 'create',
    '--name', "worker-$VmName",
    '--resource-group', $ResourceGroup,
    '--template-file', $templateFile,
    '--parameters',
    "location=$Location",
    "vmName=$VmName",
    "vmSize=$VmSize",
    "adminUsername=$AdminUsername",
    "sshPublicKey=$sshPublicKey",
    "sshSourceAddressPrefix=$SshSourceAddressPrefix",
    '--query', 'properties.outputs',
    '--output', 'json',
    '--only-show-errors'
)