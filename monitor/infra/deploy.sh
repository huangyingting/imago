#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 --subscription ID --tenant-id ID --resource-group NAME --location REGION \\"
  echo "          --environment-name NAME --function-app-name NAME \\"
  echo "          --config function-config.json --notification-recipients EMAILS \\"
  echo "          [--schedule NCRONTAB]"
  echo "          [--management-require-entra --management-client-id UUID]"
}

SUBSCRIPTION_ID=""
TENANT_ID=""
RESOURCE_GROUP=""
LOCATION=""
ENVIRONMENT_NAME=""
FUNCTION_APP_NAME=""
CONFIG_FILE=""
NOTIFICATION_RECIPIENTS=""
SCHEDULE="0 */10 * * * *"
MANAGEMENT_REQUIRE_ENTRA=false
MANAGEMENT_CLIENT_ID=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --subscription) SUBSCRIPTION_ID="$2"; shift 2 ;;
    --tenant-id) TENANT_ID="$2"; shift 2 ;;
    --resource-group) RESOURCE_GROUP="$2"; shift 2 ;;
    --location) LOCATION="$2"; shift 2 ;;
    --environment-name) ENVIRONMENT_NAME="$2"; shift 2 ;;
    --function-app-name) FUNCTION_APP_NAME="$2"; shift 2 ;;
    --config) CONFIG_FILE="$2"; shift 2 ;;
    --notification-recipients) NOTIFICATION_RECIPIENTS="$2"; shift 2 ;;
    --schedule) SCHEDULE="$2"; shift 2 ;;
    --management-require-entra) MANAGEMENT_REQUIRE_ENTRA=true; shift ;;
    --management-client-id) MANAGEMENT_CLIENT_ID="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$SUBSCRIPTION_ID" || -z "$TENANT_ID" || -z "$RESOURCE_GROUP" ||
  -z "$LOCATION" || -z "$ENVIRONMENT_NAME" ||
  -z "$FUNCTION_APP_NAME" || -z "$CONFIG_FILE" ||
  -z "$NOTIFICATION_RECIPIENTS" ]]; then
  usage >&2
  exit 2
fi

for command in az func python3; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "Required command not found: $command" >&2
    exit 2
  fi
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
WORK_DIR="$(mktemp -d)"
PARAMETERS_FILE="$WORK_DIR/parameters.json"
PACKAGE_DIR="$WORK_DIR/function-package"

cleanup() {
  rm -rf -- "$WORK_DIR"
}
trap cleanup EXIT

PREPARE_ARGS=(
  --config "$CONFIG_FILE"
  --output "$PARAMETERS_FILE"
  --environment-name "$ENVIRONMENT_NAME"
  --function-app-name "$FUNCTION_APP_NAME"
  --location "$LOCATION"
  --schedule "$SCHEDULE"
  --notification-recipients "$NOTIFICATION_RECIPIENTS"
  --management-client-id "$MANAGEMENT_CLIENT_ID"
)
if [[ "$MANAGEMENT_REQUIRE_ENTRA" == true ]]; then
  PREPARE_ARGS+=(--management-require-entra)
fi
python3 "$SCRIPT_DIR/prepare_parameters.py" "${PREPARE_ARGS[@]}"

az account set --subscription "$SUBSCRIPTION_ID"

ACTUAL_TENANT_ID="$(
  az account show \
    --subscription "$SUBSCRIPTION_ID" \
    --query tenantId \
    --output tsv
)"
ACTUAL_TENANT_ID_NORMALIZED="$(printf '%s' "$ACTUAL_TENANT_ID" | tr '[:upper:]' '[:lower:]')"
TENANT_ID_NORMALIZED="$(printf '%s' "$TENANT_ID" | tr '[:upper:]' '[:lower:]')"
if [[ "$ACTUAL_TENANT_ID_NORMALIZED" != "$TENANT_ID_NORMALIZED" ]]; then
  echo "Subscription $SUBSCRIPTION_ID belongs to tenant $ACTUAL_TENANT_ID, not $TENANT_ID" >&2
  exit 2
fi

FLEX_LOCATION_COUNT="$(
  az functionapp list-flexconsumption-locations \
    --query "[?name=='$LOCATION'] | length(@)" \
    --output tsv
)"
if [[ "$FLEX_LOCATION_COUNT" == "0" ]]; then
  echo "Flex Consumption is not available in region: $LOCATION" >&2
  exit 2
fi

az group create \
  --name "$RESOURCE_GROUP" \
  --location "$LOCATION" \
  --output none

DEPLOYMENT_NAME="imago-${ENVIRONMENT_NAME}"
az deployment group create \
  --name "$DEPLOYMENT_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --template-file "$SCRIPT_DIR/main.bicep" \
  --parameters "@$PARAMETERS_FILE" \
  --output none

FUNCTION_APP_NAME="$(
  az deployment group show \
    --name "$DEPLOYMENT_NAME" \
    --resource-group "$RESOURCE_GROUP" \
    --query "properties.outputs.functionAppName.value" \
    --output tsv
)"
STORAGE_ACCOUNT_NAME="$(
  az deployment group show \
    --name "$DEPLOYMENT_NAME" \
    --resource-group "$RESOURCE_GROUP" \
    --query "properties.outputs.storageAccountName.value" \
    --output tsv
)"
DEPLOYMENT_CONTAINER_NAME="$(
  az deployment group show \
    --name "$DEPLOYMENT_NAME" \
    --resource-group "$RESOURCE_GROUP" \
    --query "properties.outputs.deploymentContainer.value" \
    --output tsv
)"

# Refresh this binding after the system identity and its Blob role exist so
# One Deploy uses the identity instead of an unauthenticated storage binding.
echo "Refreshing identity-based deployment storage binding..."
az functionapp deployment config set \
  --subscription "$SUBSCRIPTION_ID" \
  --resource-group "$RESOURCE_GROUP" \
  --name "$FUNCTION_APP_NAME" \
  --deployment-storage-name "$STORAGE_ACCOUNT_NAME" \
  --deployment-storage-container-name "$DEPLOYMENT_CONTAINER_NAME" \
  --deployment-storage-auth-type SystemAssignedIdentity \
  --output none

az functionapp restart \
  --subscription "$SUBSCRIPTION_ID" \
  --resource-group "$RESOURCE_GROUP" \
  --name "$FUNCTION_APP_NAME" \
  --output none

mkdir -p "$PACKAGE_DIR/hooks"
cp \
  "$PROJECT_ROOT/azure_client.py" \
  "$PROJECT_ROOT/blob_command_store.py" \
  "$PROJECT_ROOT/blob_state_store.py" \
  "$PROJECT_ROOT/command_store.py" \
  "$PROJECT_ROOT/control_store.py" \
  "$PROJECT_ROOT/durability.py" \
  "$PROJECT_ROOT/file_control_store.py" \
  "$PROJECT_ROOT/function_app.py" \
  "$PROJECT_ROOT/guest_actions.py" \
  "$PROJECT_ROOT/host.json" \
  "$PROJECT_ROOT/management.py" \
  "$PROJECT_ROOT/management_auth.py" \
  "$PROJECT_ROOT/monitor.py" \
  "$PROJECT_ROOT/notifications.py" \
  "$PROJECT_ROOT/requirements.txt" \
  "$PROJECT_ROOT/service_config.py" \
  "$PROJECT_ROOT/state_store.py" \
  "$PROJECT_ROOT/state_upgrade.py" \
  "$PACKAGE_DIR/"
cp "$PROJECT_ROOT/hooks/__init__.py" "$PACKAGE_DIR/hooks/"

echo "Publishing Function App $FUNCTION_APP_NAME..."
(
  cd "$PACKAGE_DIR"
  func azure functionapp publish "$FUNCTION_APP_NAME" --python --build remote
)

EXPECTED_FUNCTIONS=(
  management_command
  management_enable_vm
  management_list_commands
  management_list_vms
  management_replace_services
  management_service_monitoring
  management_set_control
  management_submit_command
  management_test_notification
  management_unlock_recovery
  monitor_timer
)
REGISTERED_FUNCTIONS="$(
  az functionapp function list \
    --subscription "$SUBSCRIPTION_ID" \
    --resource-group "$RESOURCE_GROUP" \
    --name "$FUNCTION_APP_NAME" \
    --query '[].name' \
    --output tsv
)"
MISSING_FUNCTIONS=()
for FUNCTION_NAME in "${EXPECTED_FUNCTIONS[@]}"; do
  if ! printf '%s\n' "$REGISTERED_FUNCTIONS" |
    grep -Fqx "$FUNCTION_APP_NAME/$FUNCTION_NAME"; then
    MISSING_FUNCTIONS+=("$FUNCTION_NAME")
  fi
done
if [[ ${#MISSING_FUNCTIONS[@]} -gt 0 ]]; then
  echo "Function publication completed, but trigger discovery is incomplete." >&2
  printf 'Missing: %s\n' "${MISSING_FUNCTIONS[*]}" >&2
  exit 1
fi
echo "Verified ${#EXPECTED_FUNCTIONS[@]} registered functions."

echo "Deployment completed: $FUNCTION_APP_NAME"
echo "Managed identity RBAC can take several minutes to propagate."
