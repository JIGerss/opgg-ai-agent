param(
    [string]$BaseUrl = "http://127.0.0.1:8000/v1",
    [string]$Model = "bge-m3"
)

$ErrorActionPreference = "Stop"
# Default endpoint resolves to http://127.0.0.1:8000/v1/embeddings.
$Endpoint = $BaseUrl.TrimEnd("/") + "/embeddings"
$Body = @{
    model = $Model
    input = @("Ahri mid Malignance build")
} | ConvertTo-Json

$Response = Invoke-RestMethod `
    -Method Post `
    -Uri $Endpoint `
    -Headers @{ Authorization = "Bearer dummy" } `
    -ContentType "application/json" `
    -Body $Body

$Dimensions = $Response.data[0].embedding.Count
Write-Output "BGE-M3 embedding endpoint is healthy."
Write-Output "Endpoint: $Endpoint"
Write-Output "Model: $Model"
Write-Output "Dimensions: $Dimensions"
