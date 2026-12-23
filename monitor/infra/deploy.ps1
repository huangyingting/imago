[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string]$SubscriptionId,

    [Parameter(Mandatory)]
    [ValidatePattern('^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$')]
    [string]$TenantId,

    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string]$ResourceGroup,

    [Parameter(Mandatory)]
    [ValidatePattern('^[a-z0-9]+$')]
    [string]$Location,

    [Parameter(Mandatory)]
    [ValidatePattern('^[a-z0-9](?:[a-z0-9-]{0,18}[a-z0-9])$')]
    [string]$EnvironmentName,

    [Parameter(Mandatory)]
    [ValidatePattern('^[a-z0-9](?:[a-z0-9-]{0,58}[a-z0-9])$')]
    [string]$FunctionAppName,

    [Parameter(Mandatory)]
    [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })]
    [string]$ConfigFile,

    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string]$NotificationRecipients,

    [string]$Schedule = '0 */10 * * * *',

    [switch]$ManagementRequireEntra,

    [string]$ManagementClientId = ''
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

    throw 'Azure CLI was not found. Install Azure CLI 2.60 or later.'
}

function Resolve-ExternalCommand {
    param(
        [Parameter(Mandatory)]
        [string[]]$Names,

        [Parameter(Mandatory)]
        [string]$InstallMessage
    )

    foreach ($name in $Names) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -ne $command) {
            return $command.Source
        }
    }
    throw $InstallMessage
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

function Invoke-CheckedCommand {
    param(
        [Parameter(Mandatory)]
        [string]$Executable,

        [Parameter(Mandatory)]
        [string[]]$Arguments,

        [Parameter(Mandatory)]
        [string]$Description
    )

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Description failed with exit code $LASTEXITCODE"
    }
}

$script:AzureCli = Resolve-AzureCli
$python = Resolve-ExternalCommand `
    -Names @('python.exe', 'python') `
    -InstallMessage 'Python was not found. Install Python 3.12 and activate the project virtual environment.'
$func = Resolve-ExternalCommand `
    -Names @('func.cmd', 'func') `
    -InstallMessage 'Azure Functions Core Tools 4 was not found.'

$scriptDirectory = $PSScriptRoot
$projectRoot = Split-Path -Parent $scriptDirectory
$resolvedConfigFile = (Resolve-Path -LiteralPath $ConfigFile).Path
$workDirectory = Join-Path ([System.IO.Path]::GetTempPath()) "imago-monitor-$([guid]::NewGuid())"
$parametersFile = Join-Path $workDirectory 'parameters.json'
$packageDirectory = Join-Path $workDirectory 'function-package'

New-Item -ItemType Directory -Path $packageDirectory -Force | Out-Null

try {
    $prepareArguments = @(
        (Join-Path $scriptDirectory 'prepare_parameters.py'),
        '--config', $resolvedConfigFile,
        '--output', $parametersFile,
        '--environment-name', $EnvironmentName,
        '--function-app-name', $FunctionAppName,
        '--location', $Location,
        '--schedule', $Schedule,
        '--notification-recipients', $NotificationRecipients,
        '--management-client-id', $ManagementClientId
    )
    if ($ManagementRequireEntra) { $prepareArguments += '--management-require-entra' }
    Invoke-CheckedCommand `
        -Executable $python `
        -Arguments $prepareArguments `
        -Description 'Configuration validation'

    Invoke-AzureCli -Arguments @(
        'account', 'set',
        '--subscription', $SubscriptionId,
        '--only-show-errors'
    )

    $actualTenantId = (
        Invoke-AzureCli -Arguments @(
            'account', 'show',
            '--subscription', $SubscriptionId,
            '--query', 'tenantId',
            '--output', 'tsv',
            '--only-show-errors'
        ) | Out-String
    ).Trim()
    if ($actualTenantId -ine $TenantId) {
        throw "Subscription $SubscriptionId belongs to tenant $actualTenantId, not $TenantId"
    }

    $flexLocationCount = (
        Invoke-AzureCli -Arguments @(
            'functionapp', 'list-flexconsumption-locations',
            '--query', "[?name=='$Location'] | length(@)",
            '--output', 'tsv',
            '--only-show-errors'
        ) | Out-String
    ).Trim()
    if ($flexLocationCount -eq '0') {
        throw "Flex Consumption is not available in region: $Location"
    }

    Invoke-AzureCli -Arguments @(
        'group', 'create',
        '--name', $ResourceGroup,
        '--location', $Location,
        '--output', 'none',
        '--only-show-errors'
    )

    $deploymentName = "imago-$EnvironmentName"
    Invoke-AzureCli -Arguments @(
        'deployment', 'group', 'create',
        '--name', $deploymentName,
        '--resource-group', $ResourceGroup,
        '--template-file', (Join-Path $scriptDirectory 'main.bicep'),
        '--parameters', "@$parametersFile",
        '--output', 'none',
        '--only-show-errors'
    )

    $functionAppName = (
        Invoke-AzureCli -Arguments @(
            'deployment', 'group', 'show',
            '--name', $deploymentName,
            '--resource-group', $ResourceGroup,
            '--query', 'properties.outputs.functionAppName.value',
            '--output', 'tsv',
            '--only-show-errors'
        ) | Out-String
    ).Trim()
    $storageAccountName = (
        Invoke-AzureCli -Arguments @(
            'deployment', 'group', 'show',
            '--name', $deploymentName,
            '--resource-group', $ResourceGroup,
            '--query', 'properties.outputs.storageAccountName.value',
            '--output', 'tsv',
            '--only-show-errors'
        ) | Out-String
    ).Trim()
    $deploymentContainerName = (
        Invoke-AzureCli -Arguments @(
            'deployment', 'group', 'show',
            '--name', $deploymentName,
            '--resource-group', $ResourceGroup,
            '--query', 'properties.outputs.deploymentContainer.value',
            '--output', 'tsv',
            '--only-show-errors'
        ) | Out-String
    ).Trim()
    if (-not $functionAppName -or -not $storageAccountName -or -not $deploymentContainerName) {
        throw 'The ARM deployment did not return all required outputs.'
    }

    # Refresh this after the Function identity and Blob role exist so One
    # Deploy uses the identity instead of an unauthenticated storage binding.
    Write-Host 'Refreshing identity-based deployment storage binding...'
    Invoke-AzureCli -Arguments @(
        'functionapp', 'deployment', 'config', 'set',
        '--subscription', $SubscriptionId,
        '--resource-group', $ResourceGroup,
        '--name', $functionAppName,
        '--deployment-storage-name', $storageAccountName,
        '--deployment-storage-container-name', $deploymentContainerName,
        '--deployment-storage-auth-type', 'SystemAssignedIdentity',
        '--output', 'none',
        '--only-show-errors'
    )

    Invoke-AzureCli -Arguments @(
        'functionapp', 'restart',
        '--subscription', $SubscriptionId,
        '--resource-group', $ResourceGroup,
        '--name', $functionAppName,
        '--output', 'none',
        '--only-show-errors'
    )

    $hooksDirectory = Join-Path $packageDirectory 'hooks'
    New-Item -ItemType Directory -Path $hooksDirectory -Force | Out-Null
    foreach ($file in @(
        'azure_client.py',
        'blob_command_store.py',
        'blob_state_store.py',
        'command_store.py',
        'control_store.py',
        'durability.py',
        'file_control_store.py',
        'function_app.py',
        'guest_actions.py',
        'host.json',
        'management.py',
        'management_auth.py',
        'monitor.py',
        'notifications.py',
        'requirements.txt',
        'service_config.py',
        'state_store.py'
    )) {
        Copy-Item -LiteralPath (Join-Path $projectRoot $file) -Destination $packageDirectory
    }
    Copy-Item `
        -LiteralPath (Join-Path $projectRoot 'hooks\__init__.py') `
        -Destination $hooksDirectory

    Write-Host "Publishing Function App $functionAppName..."
    Push-Location $packageDirectory
    try {
        Invoke-CheckedCommand `
            -Executable $func `
            -Arguments @(
                'azure', 'functionapp', 'publish', $functionAppName,
                '--python', '--build', 'remote'
            ) `
            -Description 'Function publication'
    }
    finally {
        Pop-Location
    }

    $expectedFunctionNames = @(
        'management_command',
        'management_enable_vm',
        'management_list_commands',
        'management_list_vms',
        'management_replace_services',
        'management_service_monitoring',
        'management_set_control',
        'management_submit_command',
        'management_test_notification',
        'management_unlock_recovery',
        'monitor_timer'
    )
    $registeredFunctionOutput = (
        Invoke-AzureCli -Arguments @(
            'functionapp', 'function', 'list',
            '--subscription', $SubscriptionId,
            '--resource-group', $ResourceGroup,
            '--name', $functionAppName,
            '--query', '[].name',
            '--output', 'tsv',
            '--only-show-errors'
        ) | Out-String
    )
    $registeredFunctionNames = @(
        $registeredFunctionOutput -split '\r?\n' |
            ForEach-Object { $_.Trim() } |
            Where-Object { $_ }
    )
    $missingFunctionNames = @(
        $expectedFunctionNames | Where-Object {
            $registeredFunctionNames -notcontains "$functionAppName/$_"
        }
    )
    if ($missingFunctionNames.Count -gt 0) {
        throw (
            'Function publication completed, but trigger discovery is ' +
            "incomplete. Missing: $($missingFunctionNames -join ', ')"
        )
    }
    Write-Host "Verified $($expectedFunctionNames.Count) registered functions."

    Write-Host "Deployment completed: $functionAppName"
    Write-Host 'Managed identity RBAC can take several minutes to propagate.'
}
finally {
    if (Test-Path -LiteralPath $workDirectory) {
        Remove-Item -LiteralPath $workDirectory -Recurse -Force
    }
}
