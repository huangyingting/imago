@description('Short environment name used to generate globally unique resources.')
@minLength(2)
@maxLength(20)
param environmentName string

@description('Azure region for the Function App and storage resources.')
param location string = resourceGroup().location

@description('Globally unique name of the Azure Function App.')
@minLength(2)
@maxLength(60)
param functionAppName string

@description('Validated imago-monitor configuration stored as a Function App setting.')
param monitorConfig object

@description('Resource groups whose VMs the Function managed identity can control.')
param monitoredVmScopes array

@description('Six-field NCRONTAB schedule. The default runs every ten minutes.')
param monitorSchedule string = '0 */10 * * * *'

@description('Comma-separated email recipients for new containment incidents. The deployment scripts pass it from --notification-recipients / -NotificationRecipients.')
param notificationRecipients string

@description('Require Microsoft Entra platform authentication and monitor app roles for HTTP management.')
param managementRequireEntra bool = false

@description('Microsoft Entra app registration client ID for the management API when authentication is enabled.')
param managementClientId string = ''

@description('Name of the dedicated VNet used for Flex outbound integration and Storage private endpoints.')
param virtualNetworkName string = 'vnet-imago-${take(environmentName, 12)}-${take(toLower(uniqueString(subscription().id, resourceGroup().id, environmentName)), 8)}'

@description('Address space for the dedicated Function VNet.')
param virtualNetworkAddressPrefix string = '10.43.0.0/16'

@description('Address prefix for the Flex Consumption integration subnet.')
param functionIntegrationSubnetAddressPrefix string = '10.43.0.0/26'

@description('Address prefix for the Storage private endpoint subnet.')
param privateEndpointSubnetAddressPrefix string = '10.43.1.0/24'

@description('Tags applied to the dedicated VNet and Storage private endpoints.')
param networkResourceTags object = {
  project: 'imago-monitor'
  environment: environmentName
}

@description('Maximum number of Flex Consumption instances.')
@minValue(40)
@maxValue(1000)
param maximumInstanceCount int = 40

@description('Memory allocated to each Flex Consumption instance.')
@allowed([
  2048
  4096
])
param instanceMemoryMB int = 2048

var resourceToken = toLower(uniqueString(subscription().id, resourceGroup().id, environmentName))
var storageAccountName = 'stimago${take(resourceToken, 17)}'
var deploymentContainerName = 'function-releases'
var stateContainerName = 'monitor-state'
var functionIntegrationSubnetName = 'snet-flex-integration'
var privateEndpointSubnetName = 'snet-private-endpoints'
var functionIntegrationSubnetId = resourceId('Microsoft.Network/virtualNetworks/subnets', virtualNetworkName, functionIntegrationSubnetName)
var privateEndpointSubnetId = resourceId('Microsoft.Network/virtualNetworks/subnets', virtualNetworkName, privateEndpointSubnetName)
var storagePrivateLinkServices = [
  {
    name: 'blob'
    privateDnsZoneName: 'privatelink.blob.${environment().suffixes.storage}'
  }
  {
    name: 'queue'
    privateDnsZoneName: 'privatelink.queue.${environment().suffixes.storage}'
  }
  {
    name: 'table'
    privateDnsZoneName: 'privatelink.table.${environment().suffixes.storage}'
  }
]

// Identity-backed host storage needs data-plane access to its Blob, Queue,
// and Table services. Blob Owner also covers deployment and monitor state.
// These are the public Azure built-in role definition IDs (Storage Blob Data
// Owner, Storage Queue Data Contributor, Storage Table Data Contributor, and
// Communication and Email Service Owner); they are the same in every tenant.
var storageBlobDataOwnerRoleId = 'b7e6dc6d-f1e8-4753-8033-0f276bb0955b'
var storageQueueDataContributorRoleId = '974c5e8b-45b9-4653-ba55-5f855dd0fb88'
var storageTableDataContributorRoleId = '0a9a7e1f-b9d0-4cc4-a60d-0319b160aaa3'
var communicationAndEmailServiceOwnerRoleId = '09976791-48a7-449e-bb21-39d1a415f350'
var emailServiceName = 'email-imago-${take(resourceToken, 12)}'
var communicationServiceName = 'cs-imago-${take(resourceToken, 12)}'

resource emailService 'Microsoft.Communication/emailServices@2023-03-31' = {
  name: emailServiceName
  location: 'global'
  properties: {
    dataLocation: 'United States'
  }
}

resource emailDomain 'Microsoft.Communication/emailServices/domains@2023-03-31' = {
  parent: emailService
  name: 'AzureManagedDomain'
  location: 'global'
  properties: {
    domainManagement: 'AzureManaged'
  }
}

resource communicationService 'Microsoft.Communication/communicationServices@2023-03-31' = {
  name: communicationServiceName
  location: 'global'
  properties: {
    dataLocation: 'United States'
    linkedDomains: [
      emailDomain.id
    ]
  }
}

resource virtualNetwork 'Microsoft.Network/virtualNetworks@2024-05-01' = {
  name: virtualNetworkName
  location: location
  tags: networkResourceTags
  properties: {
    addressSpace: {
      addressPrefixes: [
        virtualNetworkAddressPrefix
      ]
    }
    subnets: [
      {
        name: functionIntegrationSubnetName
        properties: {
          addressPrefix: functionIntegrationSubnetAddressPrefix
          delegations: [
            {
              name: 'flexConsumption'
              properties: {
                serviceName: 'Microsoft.App/environments'
              }
            }
          ]
        }
      }
      {
        name: privateEndpointSubnetName
        properties: {
          addressPrefix: privateEndpointSubnetAddressPrefix
          privateEndpointNetworkPolicies: 'Disabled'
        }
      }
    ]
  }
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: storageAccountName
  location: location
  kind: 'StorageV2'
  sku: {
    name: 'Standard_LRS'
  }
  properties: {
    accessTier: 'Hot'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false
    defaultToOAuthAuthentication: true
    minimumTlsVersion: 'TLS1_2'
    networkAcls: {
      bypass: 'AzureServices'
      defaultAction: 'Deny'
    }
    publicNetworkAccess: 'Disabled'
    supportsHttpsTrafficOnly: true
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
  properties: {
    deleteRetentionPolicy: {
      enabled: true
      days: 7
    }
  }
}

resource deploymentContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: deploymentContainerName
  properties: {
    publicAccess: 'None'
  }
}

resource stateContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: stateContainerName
  properties: {
    publicAccess: 'None'
  }
}

resource storagePrivateDnsZones 'Microsoft.Network/privateDnsZones@2024-06-01' = [for privateLinkService in storagePrivateLinkServices: {
  name: privateLinkService.privateDnsZoneName
  location: 'global'
}]

resource storagePrivateDnsZoneLinks 'Microsoft.Network/privateDnsZones/virtualNetworkLinks@2024-06-01' = [for (privateLinkService, index) in storagePrivateLinkServices: {
  parent: storagePrivateDnsZones[index]
  name: 'link-${privateLinkService.name}'
  location: 'global'
  properties: {
    registrationEnabled: false
    resolutionPolicy: 'Default'
    virtualNetwork: {
      id: virtualNetwork.id
    }
  }
}]

resource storagePrivateEndpoints 'Microsoft.Network/privateEndpoints@2024-05-01' = [for privateLinkService in storagePrivateLinkServices: {
  name: 'pe-${storageAccountName}-${privateLinkService.name}'
  location: location
  tags: networkResourceTags
  properties: {
    subnet: {
      id: privateEndpointSubnetId
    }
    privateLinkServiceConnections: [
      {
        name: 'psc-${storageAccountName}-${privateLinkService.name}'
        properties: {
          privateLinkServiceId: storage.id
          groupIds: [
            privateLinkService.name
          ]
        }
      }
    ]
  }
  dependsOn: [
    virtualNetwork
  ]
}]

resource storagePrivateDnsZoneGroups 'Microsoft.Network/privateEndpoints/privateDnsZoneGroups@2024-05-01' = [for (privateLinkService, index) in storagePrivateLinkServices: {
  parent: storagePrivateEndpoints[index]
  name: 'default'
  properties: {
    privateDnsZoneConfigs: [
      {
        name: privateLinkService.name
        properties: {
          privateDnsZoneId: storagePrivateDnsZones[index].id
        }
      }
    ]
  }
}]

resource appServicePlan 'Microsoft.Web/serverfarms@2024-04-01' = {
  name: 'plan-imago-${take(resourceToken, 8)}'
  location: location
  kind: 'functionapp'
  sku: {
    tier: 'FlexConsumption'
    name: 'FC1'
  }
  properties: {
    reserved: true
  }
}

resource functionApp 'Microsoft.Web/sites@2024-04-01' = {
  name: functionAppName
  location: location
  kind: 'functionapp,linux'
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    serverFarmId: appServicePlan.id
    httpsOnly: true
    virtualNetworkSubnetId: functionIntegrationSubnetId
    siteConfig: {
      minTlsVersion: '1.2'
      vnetRouteAllEnabled: true
    }
    functionAppConfig: {
      deployment: {
        storage: {
          type: 'blobContainer'
          value: '${storage.properties.primaryEndpoints.blob}${deploymentContainerName}'
          authentication: {
            type: 'SystemAssignedIdentity'
          }
        }
      }
      scaleAndConcurrency: {
        maximumInstanceCount: maximumInstanceCount
        instanceMemoryMB: instanceMemoryMB
      }
      runtime: {
        name: 'python'
        version: '3.12'
      }
    }
  }
  dependsOn: [
    deploymentContainer
    stateContainer
    storagePrivateDnsZoneGroups
  ]

  resource appSettings 'config' = {
    name: 'appsettings'
    properties: {
      FUNCTIONS_EXTENSION_VERSION: '~4'
      AzureWebJobsFeatureFlags: 'EnableWorkerIndexing'
      AzureWebJobsStorage__credential: 'managedidentity'
      AzureWebJobsStorage__blobServiceUri: storage.properties.primaryEndpoints.blob
      AzureWebJobsStorage__queueServiceUri: storage.properties.primaryEndpoints.queue
      AzureWebJobsStorage__tableServiceUri: storage.properties.primaryEndpoints.table
      IMAGO_MONITOR_CONFIG_JSON: string(monitorConfig)
      IMAGO_MONITOR_SCHEDULE: monitorSchedule
      IMAGO_STATE_ACCOUNT_URL: storage.properties.primaryEndpoints.blob
      IMAGO_STATE_CONTAINER: stateContainerName
      IMAGO_STATE_BLOB: 'state.json'
      IMAGO_CONTROL_BLOB: 'control.json'
      IMAGO_COMMAND_PREFIX: 'commands'
      IMAGO_EMAIL_ENDPOINT: 'https://${communicationService.name}.communication.azure.com'
      IMAGO_EMAIL_RECIPIENTS: notificationRecipients
      IMAGO_EMAIL_SENDER: 'DoNotReply@${emailDomain.properties.mailFromSenderDomain}'
      IMAGO_NOTIFICATION_PREFIX: 'notifications'
      IMAGO_MANAGEMENT_REQUIRE_ENTRA: string(managementRequireEntra)
    }
  }
}

resource managementAuthentication 'Microsoft.Web/sites/config@2023-12-01' = if (managementRequireEntra) {
  parent: functionApp
  name: 'authsettingsV2'
  properties: {
    platform: {
      enabled: true
      runtimeVersion: '~1'
    }
    globalValidation: {
      requireAuthentication: true
      unauthenticatedClientAction: 'Return401'
      redirectToProvider: 'azureactivedirectory'
    }
    identityProviders: {
      azureActiveDirectory: {
        enabled: true
        registration: {
          openIdIssuer: '${environment().authentication.loginEndpoint}${tenant().tenantId}/v2.0'
          clientId: managementClientId
        }
        validation: {
          allowedAudiences: [
            'api://${managementClientId}'
          ]
        }
      }
    }
  }
}

resource storageBlobOwner 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, functionApp.id, storageBlobDataOwnerRoleId)
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', storageBlobDataOwnerRoleId)
    principalId: functionApp.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

resource storageQueueContributor 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, functionApp.id, storageQueueDataContributorRoleId)
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', storageQueueDataContributorRoleId)
    principalId: functionApp.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

resource storageTableContributor 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, functionApp.id, storageTableDataContributorRoleId)
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', storageTableDataContributorRoleId)
    principalId: functionApp.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

resource communicationEmailOwner 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(communicationService.id, functionApp.id, communicationAndEmailServiceOwnerRoleId)
  scope: communicationService
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', communicationAndEmailServiceOwnerRoleId)
    principalId: functionApp.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

module vmRoleAssignments 'vm-role-assignment.bicep' = [
  for (vmScope, index) in monitoredVmScopes: {
    name: 'vm-role-${index}-${take(uniqueString(vmScope.subscriptionId, vmScope.resourceGroup), 8)}'
    scope: resourceGroup(vmScope.subscriptionId, vmScope.resourceGroup)
    params: {
      principalId: functionApp.identity.principalId
    }
  }
]

output functionAppName string = functionApp.name
output functionPrincipalId string = functionApp.identity.principalId
output storageAccountName string = storage.name
output deploymentContainer string = deploymentContainer.name
output stateAccountUrl string = storage.properties.primaryEndpoints.blob
output stateContainer string = stateContainer.name
output virtualNetworkName string = virtualNetwork.name
