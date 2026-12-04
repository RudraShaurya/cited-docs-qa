<#
.SYNOPSIS
    Deploys cited-docs-qa to Azure (infra/main.bicep) and loads the documents.

.DESCRIPTION
    Reads the Foundry settings (AZURE_OPENAI_*) from .env, creates or updates
    the resource group, deploys the template, ingests data/raw into the new
    PostgreSQL database from this machine, and waits for the app to answer.
    Safe to re-run: the PostgreSQL password is read back from Key Vault.

    Requires: az login, Docker not needed (the image comes from GHCR).
    Costs money while deployed (mostly PostgreSQL, ~US$15-20/month);
    infra/teardown.ps1 deletes everything.

.EXAMPLE
    ./infra/deploy.ps1 -Location australiaeast
#>
param(
    [string]$ResourceGroup = "rg-cited-docs-qa",
    [string]$Location = "australiaeast",
    [string]$Image = "ghcr.io/rudrashaurya/cited-docs-qa:latest"
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent

function Invoke-Az {
    # Runs az and stops on failure; PowerShell 5.1 doesn't do that for native commands.
    $output = & az @args
    if ($LASTEXITCODE -ne 0) { throw "az $($args[0..1] -join ' ') failed (exit $LASTEXITCODE)" }
    return $output
}

function Read-DotEnv([string]$Path) {
    $values = @{}
    foreach ($line in Get-Content $Path) {
        if ($line -match '^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*)$') { $values[$Matches[1]] = $Matches[2].Trim() }
    }
    return $values
}

function New-Password {
    # Letters and digits only, so it can sit in a connection URL unescaped.
    # The "Aa1" prefix guarantees Azure's upper/lower/digit complexity rule.
    $chars = [char[]]'abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789'
    $bytes = New-Object byte[] 32
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    return "Aa1" + (-join ($bytes | ForEach-Object { $chars[$_ % $chars.Length] }))
}

# --- Preflight -----------------------------------------------------------------

$settings = Read-DotEnv (Join-Path $root ".env")
foreach ($key in "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT") {
    if (-not $settings[$key]) { throw "$key is missing from .env" }
}

Write-Host "Checking the image is publicly pullable: $Image"
$repo = ($Image -replace '^ghcr\.io/', '') -replace ':.*$', ''
try {
    Invoke-RestMethod "https://ghcr.io/token?scope=repository:${repo}:pull" | Out-Null
} catch {
    throw "Can't pull $Image anonymously. Make the GHCR package public: GitHub > Packages > cited-docs-qa > Package settings > Change visibility."
}

$account = Invoke-Az account show --query "{name:name, id:id}" -o json | ConvertFrom-Json
Write-Host "Subscription: $($account.name)"
$deployerId = Invoke-Az ad signed-in-user show --query id -o tsv
$clientIp = (Invoke-RestMethod "https://api.ipify.org").Trim()

Invoke-Az group create --name $ResourceGroup --location $Location -o none

# Reuse the PostgreSQL password on redeploys; a new one would orphan the stored URL.
$password = $null
$vaultName = & az keyvault list --resource-group $ResourceGroup --query "[0].name" -o tsv 2>$null
if ($vaultName) {
    $existingUrl = & az keyvault secret show --vault-name $vaultName --name database-url --query value -o tsv 2>$null
    if ($existingUrl -match '://[^:]+:([^@]+)@') { $password = $Matches[1] }
}
if (-not $password) { $password = New-Password }

# --- Deploy --------------------------------------------------------------------

Write-Host "Deploying infra/main.bicep to $ResourceGroup ($Location). This takes ~10 minutes the first time."
$outputs = Invoke-Az deployment group create `
    --resource-group $ResourceGroup `
    --name cited-docs-qa `
    --template-file (Join-Path $PSScriptRoot "main.bicep") `
    --parameters `
        location=$Location `
        containerImage=$Image `
        azureOpenAiEndpoint=$($settings.AZURE_OPENAI_ENDPOINT) `
        azureOpenAiDeployment=$($settings.AZURE_OPENAI_DEPLOYMENT) `
        azureOpenAiApiKey=$($settings.AZURE_OPENAI_API_KEY) `
        postgresAdminPassword=$password `
        clientIpAddress=$clientIp `
        deployerPrincipalId=$deployerId `
    --query properties.outputs -o json | ConvertFrom-Json

$appUrl = $outputs.appUrl.value

# --- Load documents ----------------------------------------------------------------

Write-Host "Loading data/raw into $($outputs.postgresHost.value)"
$env:DATABASE_URL = "postgresql://citedadmin:$password@$($outputs.postgresHost.value):5432/$($outputs.databaseName.value)?sslmode=require"
try {
    Push-Location $root
    uv run python -m app.ingest data/raw
    if ($LASTEXITCODE -ne 0) { throw "Ingestion failed" }
} finally {
    Pop-Location
    Remove-Item Env:DATABASE_URL
}

# --- Wait for the app ----------------------------------------------------------------

Write-Host "Waiting for $appUrl (a cold start can take a minute or two)"
$deadline = (Get-Date).AddMinutes(5)
$health = $null
do {
    try {
        $health = Invoke-RestMethod "$appUrl/health" -TimeoutSec 30
        if ($health.status -eq "ok") { break }
    } catch { }
    Start-Sleep -Seconds 10
} while ((Get-Date) -lt $deadline)

Write-Host ""
Write-Host "App:        $appUrl"
Write-Host "Health:     $($health.status) (database: $($health.database), llm: $($health.llm_provider))"
Write-Host "Key Vault:  $($outputs.keyVaultName.value)"
Write-Host "Traces:     Application Insights '$($outputs.appInsightsName.value)' > Transaction search"
Write-Host "Tear down:  ./infra/teardown.ps1"
