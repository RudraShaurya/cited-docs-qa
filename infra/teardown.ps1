<#
.SYNOPSIS
    Deletes the whole Azure deployment, so it stops costing money.

.DESCRIPTION
    Deletes the resource group (container app, PostgreSQL and its data, Key
    Vault, logs). Key Vault keeps deleted vaults for 7 days, which would block
    redeploying under the same name, so the vault is purged too. The Foundry
    model deployment lives elsewhere and is not touched.

.EXAMPLE
    ./infra/teardown.ps1
#>
param(
    [string]$ResourceGroup = "rg-cited-docs-qa"
)

$ErrorActionPreference = "Stop"

$exists = az group exists --name $ResourceGroup
if ($exists -ne "true") {
    Write-Host "Resource group $ResourceGroup doesn't exist; nothing to delete."
    return
}

$vault = az keyvault list --resource-group $ResourceGroup --query "[0].{name:name, location:location}" -o json | ConvertFrom-Json

Write-Host "Deleting $ResourceGroup and everything in it (this takes several minutes)..."
az group delete --name $ResourceGroup --yes
if ($LASTEXITCODE -ne 0) { throw "az group delete failed" }

if ($vault) {
    Write-Host "Purging soft-deleted Key Vault $($vault.name)..."
    az keyvault purge --name $vault.name --location $vault.location
}

Write-Host "Done. Nothing from this deployment is left running."
