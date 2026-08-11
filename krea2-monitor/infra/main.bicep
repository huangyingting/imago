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

@description('Validated krea2-monitor configuration stored as a Function App setting.')
param monitorConfig object

@description('Resource groups whose VMs the Function managed identity can control.')
param monitoredVmScopes array

@description('Six-field NCRONTAB schedule. The default runs every five minutes.')
param monitorSchedule string = '0 */5 * * * *'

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
var storageAccountName = 'stkrea2${take(resourceToken, 17)}'
var deploymentContainerName = 'function-releases'
var stateContainerName = 'monitor-state'

// Storage Blob Data Owner is the minimum host-storage role documented for
// identity-backed AzureWebJobsStorage and is also used for state and deploys.
var storageBlobDataOwnerRoleId = 'b7e6dc6d-f1e8-4753-8033-0f276bb0955b'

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
      defaultAction: 'Allow'
    }
    publicNetworkAccess: 'Enabled'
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

resource appServicePlan 'Microsoft.Web/serverfarms@2024-04-01' = {
  name: 'plan-krea2-${take(resourceToken, 8)}'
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
    virtualNetworkSubnetId: null
    siteConfig: {
      minTlsVersion: '1.2'
      vnetRouteAllEnabled: false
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
        version: '3.11'
      }
    }
  }
  dependsOn: [
    deploymentContainer
    stateContainer
  ]

  resource appSettings 'config' = {
    name: 'appsettings'
    properties: {
      FUNCTIONS_EXTENSION_VERSION: '~4'
      AzureWebJobsFeatureFlags: 'EnableWorkerIndexing'
      AzureWebJobsStorage__accountName: storage.name
      AzureWebJobsStorage__credential: 'managedidentity'
      KREA2_MONITOR_CONFIG_JSON: string(monitorConfig)
      KREA2_MONITOR_SCHEDULE: monitorSchedule
      KREA2_STATE_ACCOUNT_URL: storage.properties.primaryEndpoints.blob
      KREA2_STATE_CONTAINER: stateContainerName
      KREA2_STATE_BLOB: 'state.json'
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
