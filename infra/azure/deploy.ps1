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

    [ValidateSet('Spot', 'Regular')]
    [string]$VmPriority = 'Spot',

    [ValidateRange(4, 32767)]
    [int]$DataDiskSizeGB = 128,

    [ValidateSet('Standard_LRS', 'StandardSSD_LRS', 'Premium_LRS')]
    [string]$DataDiskStorageAccountType = 'StandardSSD_LRS',

    [ValidateRange(30, 4095)]
    [int]$OsDiskSizeGB = 64,

    [Parameter(Mandatory)]
    [ValidatePattern('^[a-z_][a-z0-9_-]{0,31}$')]
    [string]$AdminUsername,

    [Parameter(Mandatory)]
    [ValidateRange(1024, 65535)]
    [int]$SshPort,

    [hashtable]$VmTags = @{},

    [Parameter(Mandatory)]
    [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })]
    [string]$SshPublicKeyFile,

    [string]$SshPrivateKeyFile,

    [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })]
    [string]$SshCertificateFile,

    [Parameter(Mandatory)]
    [ValidateScript({
        $parts = $_ -split '/', 2
        $address = $null
        $prefix = 0
        $parts.Count -eq 2 -and
            [System.Net.IPAddress]::TryParse($parts[0], [ref]$address) -and
            $address.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork -and
            [int]::TryParse($parts[1], [ref]$prefix) -and
            $prefix -ge 0 -and $prefix -le 32
    })]
    [string]$SshSourceAddressPrefix,

    [System.Security.SecureString]$CivitaiToken,

    [System.Security.SecureString]$HuggingFaceToken,

    [switch]$AllowExistingRaidFormat,

    [switch]$SkipModelDownloads,

    [switch]$SkipHuggingFaceModels,

    [string[]]$GuestConfigurationTags = @(),

    [switch]$SkipGuestConfiguration
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Resolve-AzureCli {
    $bundledPython = 'C:\Program Files\Microsoft SDKs\Azure\CLI2\python.exe'
    if (Test-Path -LiteralPath $bundledPython -PathType Leaf) {
        return [pscustomobject]@{
            Executable = $bundledPython
            Prefix = @('-IBm', 'azure.cli')
        }
    }

    foreach ($name in @('az.cmd', 'az')) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -ne $command) {
            return [pscustomobject]@{
                Executable = $command.Source
                Prefix = @()
            }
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

function ConvertTo-WslPath {
    param(
        [Parameter(Mandatory)]
        [string]$Path
    )

    $converted = (
        & $script:Wsl.Source --exec wslpath -a $Path | Out-String
    ).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $converted) {
        throw "Could not convert path for WSL: $Path"
    }
    return $converted
}

function Test-AzureVmExists {
    param(
        [Parameter(Mandatory)]
        [string]$ResourceGroupName,

        [Parameter(Mandatory)]
        [string]$Name
    )

    $arguments = @($script:AzureCli.Prefix) + @(
        'vm', 'list',
        '--resource-group', $ResourceGroupName,
        '--query', '[].name',
        '--output', 'json',
        '--only-show-errors'
    )
    $result = (& $script:AzureCli.Executable @arguments | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw "Azure CLI failed while checking VM existence: $ResourceGroupName/$Name"
    }
    $names = if ($result) {
        @($result | ConvertFrom-Json)
    }
    else {
        @()
    }
    return @($names | Where-Object { [string]$_ -ieq $Name }).Count -gt 0
}

function Get-AzureVmDataDisks {
    param(
        [Parameter(Mandatory)]
        [string]$ResourceGroupName,

        [Parameter(Mandatory)]
        [string]$Name
    )

    $arguments = @($script:AzureCli.Prefix) + @(
        'vm', 'show',
        '--resource-group', $ResourceGroupName,
        '--name', $Name,
        '--query', 'storageProfile.dataDisks[].{lun:lun,name:name,id:managedDisk.id}',
        '--output', 'json',
        '--only-show-errors'
    )
    $result = (& $script:AzureCli.Executable @arguments | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw "Azure CLI failed while reading VM data disks: $ResourceGroupName/$Name"
    }
    $attachments = if ($result) {
        @($result | ConvertFrom-Json)
    }
    else {
        @()
    }
    return @($attachments | ForEach-Object {
        $attachment = $_
        $diskArguments = @($script:AzureCli.Prefix) + @(
            'disk', 'show',
            '--ids', $attachment.id,
            '--query', '{id:id,name:name,diskSizeGB:diskSizeGB,sku:sku.name}',
            '--output', 'json',
            '--only-show-errors'
        )
        $diskResult = (
            & $script:AzureCli.Executable @diskArguments | Out-String
        ).Trim()
        if ($LASTEXITCODE -ne 0 -or -not $diskResult) {
            throw "Azure CLI failed while reading managed disk: $($attachment.id)"
        }
        $disk = $diskResult | ConvertFrom-Json
        [pscustomobject]@{
            Lun = [int]$attachment.lun
            AttachmentName = [string]$attachment.name
            Id = [string]$disk.id
            Name = [string]$disk.name
            SizeGB = [int]$disk.diskSizeGB
            Sku = [string]$disk.sku
        }
    })
}

function Assert-AzureVmDataDiskContract {
    param(
        [Parameter(Mandatory)]
        [object[]]$DataDisks,

        [Parameter(Mandatory)]
        [string]$SubscriptionId,

        [Parameter(Mandatory)]
        [string]$ResourceGroupName,

        [Parameter(Mandatory)]
        [string]$VmName,

        [Parameter(Mandatory)]
        [int]$SizeGB,

        [Parameter(Mandatory)]
        [string]$Sku
    )

    if ($DataDisks.Count -ne 4) {
        throw "Existing worker must have exactly four managed data disks; found $($DataDisks.Count)."
    }
    foreach ($index in 0..3) {
        $matches = @($DataDisks | Where-Object { $_.Lun -eq $index })
        $expectedName = "$VmName-data-$index"
        $expectedId = (
            "/subscriptions/$SubscriptionId/resourceGroups/$ResourceGroupName" +
            "/providers/Microsoft.Compute/disks/$expectedName"
        )
        if (
            $matches.Count -ne 1 -or
            $matches[0].AttachmentName -ne $expectedName -or
            $matches[0].Name -ne $expectedName -or
            $matches[0].Id -ne $expectedId -or
            $matches[0].SizeGB -ne $SizeGB -or
            $matches[0].Sku -ne $Sku
        ) {
            $actual = @(
                $matches | ForEach-Object {
                    "lun=$($_.Lun), name=$($_.Name), id=$($_.Id), " +
                    "size=$($_.SizeGB), sku=$($_.Sku)"
                }
            ) -join '; '
            throw (
                "Existing worker data disk LUN $index does not match the " +
                "managed disk contract. Expected name=$expectedName, " +
                "id=$expectedId, size=$SizeGB, sku=$Sku. Actual: $actual"
            )
        }
    }
}

function ConvertFrom-ProtectedString {
    param(
        [Parameter(Mandatory)]
        [System.Security.SecureString]$Value
    )

    $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($Value)
    try {
        return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
    }
}

$script:AzureCli = Resolve-AzureCli
$templateFile = Join-Path $PSScriptRoot 'main.bicep'
$resolvedPublicKeyFile = (Resolve-Path -LiteralPath $SshPublicKeyFile).Path
$sshPublicKey = (Get-Content -LiteralPath $resolvedPublicKeyFile -Raw).Trim()

if ($sshPublicKey -match '^---- BEGIN SSH2 PUBLIC KEY ----') {
    $sshKeygen = Get-Command ssh-keygen.exe -ErrorAction SilentlyContinue
    if ($null -eq $sshKeygen) {
        throw 'ssh-keygen is required to convert an RFC4716 public key.'
    }
    $sshPublicKey = (
        & $sshKeygen.Source -i -m RFC4716 -f $resolvedPublicKeyFile |
            Out-String
    ).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $sshPublicKey) {
        throw "Could not convert RFC4716 public key: $resolvedPublicKeyFile"
    }
}

if ($sshPublicKey -notmatch '^ssh-(?:ed25519|rsa)\s+') {
    throw 'SshPublicKeyFile must contain an OpenSSH or RFC4716 Ed25519/RSA public key.'
}

if (-not $SkipGuestConfiguration) {
    if (-not $SkipModelDownloads -and (
        $null -eq $CivitaiToken -or $CivitaiToken.Length -eq 0
    )) {
        $CivitaiToken = Read-Host 'Civitai API token' -AsSecureString
    }
    if (-not $SkipModelDownloads -and (
        $null -eq $CivitaiToken -or $CivitaiToken.Length -eq 0
    )) {
        throw 'CivitaiToken is required for model downloads. Pass a SecureString or use -SkipModelDownloads.'
    }
    if (-not $SkipModelDownloads -and -not $SkipHuggingFaceModels -and (
        $null -eq $HuggingFaceToken -or $HuggingFaceToken.Length -eq 0
    )) {
        $HuggingFaceToken = Read-Host 'Hugging Face read token' -AsSecureString
    }
    if (-not $SkipModelDownloads -and -not $SkipHuggingFaceModels -and (
        $null -eq $HuggingFaceToken -or $HuggingFaceToken.Length -eq 0
    )) {
        throw 'HuggingFaceToken is required for private model downloads. Pass a SecureString, use -SkipHuggingFaceModels, or use -SkipModelDownloads.'
    }

    $script:Wsl = Get-Command wsl.exe -ErrorAction SilentlyContinue
    if ($null -eq $script:Wsl) {
        throw 'WSL is required to run Ansible. Install WSL or use -SkipGuestConfiguration.'
    }

    if (-not $SshPrivateKeyFile) {
        if (-not $resolvedPublicKeyFile.EndsWith('.pub')) {
            throw 'Specify SshPrivateKeyFile because the public key path does not end in .pub.'
        }
        $SshPrivateKeyFile = $resolvedPublicKeyFile.Substring(
            0,
            $resolvedPublicKeyFile.Length - 4
        )
    }
    if (-not (Test-Path -LiteralPath $SshPrivateKeyFile -PathType Leaf)) {
        throw "SSH private key was not found: $SshPrivateKeyFile"
    }
    $resolvedPrivateKeyFile = (Resolve-Path -LiteralPath $SshPrivateKeyFile).Path

    $resolvedCertificateFile = $null
    if ($SshCertificateFile) {
        $resolvedCertificateFile = (Resolve-Path -LiteralPath $SshCertificateFile).Path
    }

    $script:AnsibleExecutable = (
        & $script:Wsl.Source --exec sh -lc 'command -v ansible-playbook' |
            Out-String
    ).Trim()
    $script:AnsiblePrefix = @()
    if ($LASTEXITCODE -ne 0 -or -not $script:AnsibleExecutable) {
        $script:AnsibleExecutable = (
            & $script:Wsl.Source --exec sh -lc 'command -v uvx' | Out-String
        ).Trim()
        if ($LASTEXITCODE -ne 0 -or -not $script:AnsibleExecutable) {
            throw 'Neither ansible-playbook nor uvx is installed in WSL. Install Ansible/uv or use -SkipGuestConfiguration.'
        }
        # The same ansible-core release CI validates the playbook with.
        $script:AnsiblePrefix = @('--from', 'ansible-core==2.21.7', 'ansible-playbook')
    }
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

$isNewVm = -not (
    Test-AzureVmExists -ResourceGroupName $ResourceGroup -Name $VmName
)
if (-not $isNewVm) {
    $installedDataDisks = @(
        Get-AzureVmDataDisks `
            -ResourceGroupName $ResourceGroup `
            -Name $VmName
    )
    Assert-AzureVmDataDiskContract `
        -DataDisks $installedDataDisks `
        -SubscriptionId $SubscriptionId `
        -ResourceGroupName $ResourceGroup `
        -VmName $VmName `
        -SizeGB $DataDiskSizeGB `
        -Sku $DataDiskStorageAccountType
}
$applyStandardSecurityType = $isNewVm
$applyBootstrapCustomData = $isNewVm

$deploymentParameterFile = Join-Path (
    [System.IO.Path]::GetTempPath()
) "imago-worker-parameters-$([guid]::NewGuid()).json"
$deploymentParameters = [ordered]@{
    '$schema' = 'https://schema.management.azure.com/schemas/2019-04-01/deploymentParameters.json#'
    contentVersion = '1.0.0.0'
    parameters = [ordered]@{
        location = @{ value = $Location }
        vmName = @{ value = $VmName }
        vmSize = @{ value = $VmSize }
        vmPriority = @{ value = $VmPriority }
        dataDiskSizeGB = @{ value = $DataDiskSizeGB }
        dataDiskStorageAccountType = @{
            value = $DataDiskStorageAccountType
        }
        osDiskSizeGB = @{ value = $OsDiskSizeGB }
        applyStandardSecurityType = @{ value = $applyStandardSecurityType }
        applyBootstrapCustomData = @{ value = $applyBootstrapCustomData }
        adminUsername = @{ value = $AdminUsername }
        sshPort = @{ value = $SshPort }
        vmTags = @{ value = $VmTags }
        sshPublicKey = @{ value = $sshPublicKey }
        sshSourceAddressPrefix = @{ value = $SshSourceAddressPrefix }
    }
}
try {
    [System.IO.File]::WriteAllText(
        $deploymentParameterFile,
        ($deploymentParameters | ConvertTo-Json -Depth 10),
        [System.Text.UTF8Encoding]::new($false)
    )
    $deploymentOutput = (
        Invoke-AzureCli -Arguments @(
            'deployment', 'group', 'create',
            '--name', "worker-$VmName",
            '--resource-group', $ResourceGroup,
            '--template-file', $templateFile,
            '--parameters', "@$deploymentParameterFile",
            '--query', 'properties.outputs',
            '--output', 'json',
            '--only-show-errors'
        ) | Out-String
    ).Trim()
}
finally {
    if (Test-Path -LiteralPath $deploymentParameterFile) {
        Remove-Item -LiteralPath $deploymentParameterFile -Force
    }
}
if (-not $deploymentOutput) {
    throw 'Azure deployment did not return outputs.'
}
$outputs = $deploymentOutput | ConvertFrom-Json
$publicIpAddress = $outputs.publicIpAddress.value
if (-not $publicIpAddress) {
    throw 'Azure deployment did not return the worker public IP address.'
}
# PowerShell variable names are case-insensitive, so the deployed value gets
# its own name rather than shadowing the SshPort parameter.
$deployedSshPort = [int]$outputs.sshPort.value
if ($deployedSshPort -ne $SshPort) {
    throw "Azure deployment returned unexpected SSH port: $deployedSshPort"
}

Write-Host $deploymentOutput

if (-not $SkipGuestConfiguration) {
    $ansibleDirectory = Join-Path (Split-Path -Parent $PSScriptRoot) 'ansible'
    $playbookFile = Join-Path $ansibleDirectory 'worker.yml'
    $knownHostsFile = Join-Path $ansibleDirectory 'known_hosts'
    if (-not (Test-Path -LiteralPath $knownHostsFile -PathType Leaf)) {
        New-Item -ItemType File -Path $knownHostsFile | Out-Null
    }

    $knownHostsWsl = ConvertTo-WslPath -Path $knownHostsFile
    $playbookWsl = ConvertTo-WslPath -Path $playbookFile
    $privateKeySourceWsl = ConvertTo-WslPath -Path $resolvedPrivateKeyFile
    $inventoryFile = Join-Path (
        [System.IO.Path]::GetTempPath()
    ) "imago-worker-$([guid]::NewGuid()).json"
    $wslCredentialDirectory = (
        & $script:Wsl.Source --exec mktemp -d | Out-String
    ).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $wslCredentialDirectory) {
        throw 'Could not create a temporary SSH credential directory in WSL.'
    }
    try {
        $privateKeyWsl = "$wslCredentialDirectory/private-key"
        & $script:Wsl.Source --exec cp -- $privateKeySourceWsl $privateKeyWsl
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not stage the SSH private key in WSL.'
        }
        & $script:Wsl.Source --exec chmod 0600 $privateKeyWsl
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not restrict the staged SSH private key permissions.'
        }

        $civitaiTokenWsl = $null
        if (-not $SkipModelDownloads) {
            $civitaiTokenWsl = "$wslCredentialDirectory/civitai-token"
            $civitaiTokenPlaintext = ConvertFrom-ProtectedString -Value $CivitaiToken
            try {
                $civitaiTokenPlaintext | & $script:Wsl.Source --exec sh -c `
                    'umask 077; cat > "$1"' sh $civitaiTokenWsl
                if ($LASTEXITCODE -ne 0) {
                    throw 'Could not stage the Civitai token in WSL.'
                }
            }
            finally {
                $civitaiTokenPlaintext = $null
            }
        }

        $huggingFaceTokenWsl = $null
        if (-not $SkipModelDownloads -and -not $SkipHuggingFaceModels) {
            $huggingFaceTokenWsl = "$wslCredentialDirectory/huggingface-token"
            $huggingFaceTokenPlaintext = ConvertFrom-ProtectedString -Value $HuggingFaceToken
            try {
                $huggingFaceTokenPlaintext | & $script:Wsl.Source --exec sh -c `
                    'umask 077; cat > "$1"' sh $huggingFaceTokenWsl
                if ($LASTEXITCODE -ne 0) {
                    throw 'Could not stage the Hugging Face token in WSL.'
                }
            }
            finally {
                $huggingFaceTokenPlaintext = $null
            }
        }

        $sshCommonArgs = @(
            '-o StrictHostKeyChecking=accept-new'
            "-o UserKnownHostsFile=$knownHostsWsl"
        )
        if ($resolvedCertificateFile) {
            $certificateSourceWsl = ConvertTo-WslPath -Path $resolvedCertificateFile
            $certificateWsl = "$wslCredentialDirectory/certificate.pub"
            & $script:Wsl.Source --exec cp -- `
                $certificateSourceWsl $certificateWsl
            if ($LASTEXITCODE -ne 0) {
                throw 'Could not stage the SSH certificate in WSL.'
            }
            & $script:Wsl.Source --exec chmod 0644 $certificateWsl
            if ($LASTEXITCODE -ne 0) {
                throw 'Could not set the staged SSH certificate permissions.'
            }
            $sshCommonArgs += "-o CertificateFile=$certificateWsl"
        }

        $workerHost = @{
            ansible_host = $publicIpAddress
            ansible_port = $deployedSshPort
            ansible_user = $AdminUsername
            ansible_ssh_private_key_file = $privateKeyWsl
            ansible_ssh_common_args = $sshCommonArgs -join ' '
            raid_allow_create = $true
            raid_allow_format_existing = [bool]$AllowExistingRaidFormat
            model_downloads_enabled = -not $SkipModelDownloads
            requested_model_download_authentications = if ($SkipHuggingFaceModels) {
                @('', 'civitai')
            }
            else {
                @('', 'civitai', 'huggingface')
            }
        }
        if ($civitaiTokenWsl) {
            $workerHost.civitai_token_file = $civitaiTokenWsl
        }
        if ($huggingFaceTokenWsl) {
            $workerHost.huggingface_token_file = $huggingFaceTokenWsl
        }

        $inventory = @{
            all = @{
                children = @{
                    workers = @{
                        hosts = @{
                            $VmName = $workerHost
                        }
                    }
                }
            }
        }
        [System.IO.File]::WriteAllText(
            $inventoryFile,
            ($inventory | ConvertTo-Json -Depth 10),
            [System.Text.UTF8Encoding]::new($false)
        )
        $inventoryWsl = ConvertTo-WslPath -Path $inventoryFile

        Write-Host "Configuring worker guest on $VmName ($publicIpAddress`:$deployedSshPort)..."
        $ansibleArguments = @(
            '--inventory'
            $inventoryWsl
        )
        if ($GuestConfigurationTags.Count -gt 0) {
            $ansibleArguments += @(
                '--tags'
                ($GuestConfigurationTags -join ',')
            )
        }
        $ansibleArguments += $playbookWsl
        & $script:Wsl.Source --exec $script:AnsibleExecutable `
            @script:AnsiblePrefix `
            @ansibleArguments
        if ($LASTEXITCODE -ne 0) {
            throw "Ansible guest configuration failed with exit code $LASTEXITCODE."
        }
    }
    finally {
        if (Test-Path -LiteralPath $inventoryFile) {
            Remove-Item -LiteralPath $inventoryFile -Force
        }
        & $script:Wsl.Source --exec rm -rf -- $wslCredentialDirectory
        if ($LASTEXITCODE -ne 0) {
            Write-Warning 'Could not remove the temporary WSL SSH credential directory.'
        }
    }
}