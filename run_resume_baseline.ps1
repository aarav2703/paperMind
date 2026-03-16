param(
    [string]$EnvName = "papermind",
    [switch]$WithGeneration
)

$arguments = @("run", "-n", $EnvName, "python", "scripts/run_resume_pipeline.py", "--preset", "baseline")

if ($WithGeneration) {
    $arguments += "--with-generation"
}

& conda @arguments

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
