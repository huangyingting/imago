@description('Azure region for the worker and its regional resources.')
param location string = resourceGroup().location

@description('Worker VM and Linux computer name.')
@minLength(1)
@maxLength(64)
param vmName string

@description('Azure VM size, for example Standard_NC24ads_A100_v4.')
param vmSize string

@description('Use Spot for production workers or Regular for capacity-independent tests.')
@allowed([
  'Spot'
  'Regular'
])
param vmPriority string = 'Spot'

@description('Size of each of the four managed data disks in GiB.')
@minValue(4)
@maxValue(32767)
param dataDiskSizeGB int = 128

@description('Set Standard security type when creating the VM; omit it on updates because Azure treats the property as immutable.')
param applyStandardSecurityType bool = true

@description('Linux administrator account used by Ansible.')
@minLength(1)
@maxLength(32)
param adminUsername string = 'azureuser'

@secure()
@description('OpenSSH public key for the administrator account.')
param sshPublicKey string

@description('CIDR allowed to connect over SSH, for example 203.0.113.10/32.')
param sshSourceAddressPrefix string

var dataDiskCount = 4
var sshPort = 2222
var networkName = '${vmName}-vnet'
var subnetName = 'worker'
var sshSecurityRules = [
  {
    name: 'AllowSshFromProvisioner'
    properties: {
      access: 'Allow'
      direction: 'Inbound'
      priority: 100
      protocol: 'Tcp'
      sourceAddressPrefix: sshSourceAddressPrefix
      sourcePortRange: '*'
      destinationAddressPrefix: '*'
      destinationPortRange: string(sshPort)
    }
  }
]
var configureSshScript = '''
#!/usr/bin/env bash
set -euo pipefail

port_file=/etc/ssh/sshd_config.d/90-krea2-port.conf
install -d -m 0755 /etc/ssh/sshd_config.d
install -d -m 0755 /run/sshd
printf '%s\n' 'Port __SSH_PORT__' > "$port_file"
chmod 0644 "$port_file"
/usr/sbin/sshd -t

ports=$(/usr/sbin/sshd -T | awk '$1 == "port" { print $2 }')
if [[ "$ports" != "__SSH_PORT__" ]]; then
  echo "Expected only SSH port __SSH_PORT__, got: $ports" >&2
  exit 1
fi

if systemctl list-unit-files ssh.socket --no-legend 2>/dev/null | grep -q '^ssh.socket'; then
  systemctl disable --now ssh.socket
fi
systemctl enable ssh.service
systemctl restart ssh.service
systemctl is-active --quiet ssh.service
ss -H -ltn 'sport = :__SSH_PORT__' | grep -q .
if ss -H -ltn 'sport = :22' | grep -q .; then
  echo 'SSH is still listening on port 22' >&2
  exit 1
fi
'''

resource subnetNetworkSecurityGroup 'Microsoft.Network/networkSecurityGroups@2024-05-01' = {
  name: '${vmName}-subnet-nsg'
  location: location
  properties: {
    securityRules: sshSecurityRules
  }
}

resource nicNetworkSecurityGroup 'Microsoft.Network/networkSecurityGroups@2024-05-01' = {
  name: '${vmName}-nsg'
  location: location
  properties: {
    securityRules: sshSecurityRules
  }
}

resource virtualNetwork 'Microsoft.Network/virtualNetworks@2024-05-01' = {
  name: networkName
  location: location
  properties: {
    addressSpace: {
      addressPrefixes: [
        '10.44.0.0/16'
      ]
    }
    subnets: [
      {
        name: subnetName
        properties: {
          addressPrefix: '10.44.0.0/24'
          networkSecurityGroup: {
            id: subnetNetworkSecurityGroup.id
          }
        }
      }
    ]
  }
}

resource publicIpAddress 'Microsoft.Network/publicIPAddresses@2024-05-01' = {
  name: '${vmName}-pip'
  location: location
  sku: {
    name: 'Standard'
  }
  properties: {
    publicIPAllocationMethod: 'Static'
  }
}

resource networkInterface 'Microsoft.Network/networkInterfaces@2024-05-01' = {
  name: '${vmName}-nic'
  location: location
  properties: {
    networkSecurityGroup: {
      id: nicNetworkSecurityGroup.id
    }
    ipConfigurations: [
      {
        name: 'primary'
        properties: {
          primary: true
          privateIPAllocationMethod: 'Dynamic'
          publicIPAddress: {
            id: publicIpAddress.id
          }
          subnet: {
            id: virtualNetwork.properties.subnets[0].id
          }
        }
      }
    ]
  }
}

resource dataDisks 'Microsoft.Compute/disks@2024-03-02' = [for index in range(0, dataDiskCount): {
  name: '${vmName}-data-${index}'
  location: location
  sku: {
    name: 'Premium_LRS'
  }
  properties: {
    creationData: {
      createOption: 'Empty'
    }
    diskSizeGB: dataDiskSizeGB
    networkAccessPolicy: 'DenyAll'
    publicNetworkAccess: 'Disabled'
  }
}]

resource workerVm 'Microsoft.Compute/virtualMachines@2024-11-01' = {
  name: vmName
  location: location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    hardwareProfile: {
      vmSize: vmSize
    }
    priority: vmPriority
    evictionPolicy: vmPriority == 'Spot' ? 'Deallocate' : null
    billingProfile: vmPriority == 'Spot' ? {
      maxPrice: -1
    } : null
    securityProfile: applyStandardSecurityType ? {
      securityType: 'Standard'
    } : null
    osProfile: {
      computerName: vmName
      adminUsername: adminUsername
      linuxConfiguration: {
        disablePasswordAuthentication: true
        provisionVMAgent: true
        ssh: {
          publicKeys: [
            {
              path: '/home/${adminUsername}/.ssh/authorized_keys'
              keyData: sshPublicKey
            }
          ]
        }
      }
    }
    storageProfile: {
      diskControllerType: 'SCSI'
      imageReference: {
        publisher: 'Canonical'
        offer: 'ubuntu-24_04-lts'
        sku: 'server'
        version: 'latest'
      }
      osDisk: {
        name: '${vmName}-os'
        createOption: 'FromImage'
        deleteOption: 'Delete'
        diskSizeGB: 64
        managedDisk: {
          storageAccountType: 'Premium_LRS'
        }
      }
      dataDisks: [for index in range(0, dataDiskCount): {
        name: dataDisks[index].name
        lun: index
        createOption: 'Attach'
        deleteOption: 'Detach'
        caching: 'None'
        managedDisk: {
          id: dataDisks[index].id
        }
      }]
    }
    networkProfile: {
      networkInterfaces: [
        {
          id: networkInterface.id
          properties: {
            primary: true
            deleteOption: 'Delete'
          }
        }
      ]
    }
  }
}

resource configureSshPort 'Microsoft.Compute/virtualMachines/extensions@2024-11-01' = {
  parent: workerVm
  name: 'configure-ssh-port'
  location: location
  properties: {
    publisher: 'Microsoft.Azure.Extensions'
    type: 'CustomScript'
    typeHandlerVersion: '2.1'
    autoUpgradeMinorVersion: true
    settings: {
      commandToExecute: 'echo ${base64(replace(replace(configureSshScript, '\r\n', '\n'), '__SSH_PORT__', string(sshPort)))} | base64 --decode | bash'
    }
  }
}

output vmId string = workerVm.id
output vmName string = workerVm.name
output principalId string = workerVm.identity.principalId
output publicIpAddress string = publicIpAddress.properties.ipAddress
output adminUsername string = adminUsername
output sshPort int = sshPort
output vmPriority string = vmPriority
output dataDiskSizeGB int = dataDiskSizeGB
output dataDiskLuns array = range(0, dataDiskCount)
