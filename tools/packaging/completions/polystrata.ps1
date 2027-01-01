# PowerShell completion for polystrata
# Usage: dot-source this file from your PowerShell $PROFILE:
#   . "$env:LOCALAPPDATA\PolyStrata\current\share\completions\polystrata.ps1"

Register-ArgumentCompleter -Native -CommandName @('polystrata', 'polystrata.cmd') -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)

    $commands = @(
        @{ Name = 'setup';     Tip = 'Download and configure a model for PolyStrata' }
        @{ Name = 'serve';     Tip = 'Serve an installed model or a local GGUF file' }
        @{ Name = 'stop';      Tip = 'Stop one or all background PolyStrata servers' }
        @{ Name = 'status';    Tip = 'Show running PolyStrata background and foreground servers' }
        @{ Name = 'chat';      Tip = 'Start an interactive chat session with an installed model' }
        @{ Name = 'benchmark'; Tip = 'Run speed, memory, and cache benchmarks' }
        @{ Name = 'tune';      Tip = 'Auto-tune engine flags for local hardware and model' }
        @{ Name = 'claude';    Tip = 'Configure or connect Claude Code to PolyStrata' }
        @{ Name = 'codex';     Tip = 'Configure or connect Codex CLI to PolyStrata' }
        @{ Name = 'opencode';  Tip = 'Configure or connect OpenCode to PolyStrata' }
        @{ Name = 'doctor';    Tip = 'Inspect local PolyStrata environment and runtime health' }
        @{ Name = 'update';    Tip = 'Check for or install PolyStrata updates' }
    )
    $commandNames = @($commands | ForEach-Object { $_.Name })

    $globalFlags = @('--list-models', '--model', '--port', '--url', '--api-key', '--version', '--json', '--dry-run', '--check', '-h', '--help')
    $subFlags = @{
        'setup'     = @('--family', '--model', '--yes', '--gguf-dir', '--models-dir', '--data-dir', '--context', '--vision', '-d', '--daemon', '--no-start', '--check', '--host', '--port', '--api-key', '-h', '--help')
        'serve'     = @('--model', '--port', '--host', '--api-key', '--context', '--gpu', '--gpus', '--kv', '--mmproj', '--draft', '--no-draft', '-d', '--daemon', '--timeout', '--dry-run', '--json', '-h', '--help')
        'stop'      = @('--port', '--all', '--json', '-h', '--help')
        'status'    = @('--port', '--api-key', '--json', '-h', '--help')
        'chat'      = @('--model', '--port', '--url', '--api-key', '--think', '--max-tokens', '-h', '--help')
        'benchmark' = @('--model', '--port', '--url', '--api-key', '--max-tokens', '--prompt-tokens', '--markdown', '--json', '-h', '--help')
        'tune'      = @('--fast', '--preset', '--mode', '--goal', '--model-name', '--config', '--probe-only', '--dry-run', '--json', '-h', '--help')
        'claude'    = @('--model', '--port', '--url', '--api-key', '--no-auto-start', '--dry-run', '--json', '-h', '--help')
        'codex'     = @('--model', '--port', '--url', '--api-key', '--no-auto-start', '--dry-run', '--json', '-h', '--help')
        'opencode'  = @('--model', '--port', '--url', '--api-key', '--no-auto-start', '--dry-run', '--json', '-h', '--help')
        'doctor'    = @('--port', '--url', '--json', '-h', '--help')
        'update'    = @('--check', '--dry-run', '--version', '--url', '--json', '-h', '--help')
    }

    $elements = @($commandAst.CommandElements | ForEach-Object { $_.Extent.Text })
    $subcmd = $null
    for ($i = 1; $i -lt $elements.Count; $i++) {
        if ($commandNames -contains $elements[$i]) {
            $subcmd = $elements[$i]
            break
        }
    }

    $prev = if ($elements.Count -ge 2) {
        if ([string]::IsNullOrEmpty($wordToComplete)) { $elements[$elements.Count - 1] }
        elseif ($elements.Count -ge 3) { $elements[$elements.Count - 2] }
        else { '' }
    } else { '' }

    if ($prev -eq '--family') {
        foreach ($fam in @('qwen4', 'qwen4-gsq', 'qwen36', 'gemma4', 'lfm25', 'glm', 'deepseek', 'flint', 'clover', 'ornith', 'tiel', 'minicpmv', 'minicpmo', 'nemochonk', 'muse', 'kolibri', 'inkling', 'groot')) {
            if ($fam -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($fam, $fam, 'ParameterValue', "Model family: $fam")
            }
        }
        return
    }
    if ($prev -eq '--preset') {
        foreach ($preset in @('lossless', 'balanced', 'max-speed')) {
            if ($preset -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($preset, $preset, 'ParameterValue', "Tune preset: $preset")
            }
        }
        return
    }
    if ($prev -eq '--mode') {
        foreach ($mode in @('fast', 'balanced', 'full')) {
            if ($mode -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($mode, $mode, 'ParameterValue', "Tune mode: $mode")
            }
        }
        return
    }
    if ($prev -eq '--goal') {
        foreach ($goal in @('agent', 'balanced', 'decode', 'prefill')) {
            if ($goal -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($goal, $goal, 'ParameterValue', "Tune goal: $goal")
            }
        }
        return
    }
    if ($prev -eq '--think') {
        foreach ($lvl in @('none', 'low', 'medium', 'high')) {
            if ($lvl -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($lvl, $lvl, 'ParameterValue', "Reasoning effort: $lvl")
            }
        }
        return
    }
    if ($prev -eq '--vision') {
        foreach ($mode in @('yes', 'no', 'gpu', 'cpu')) {
            if ($mode -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($mode, $mode, 'ParameterValue', "Vision mode: $mode")
            }
        }
        return
    }
    if ($prev -eq '--kv') {
        foreach ($fmt in @('fp16', 'q8_0', 'q4_0')) {
            if ($fmt -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($fmt, $fmt, 'ParameterValue', "KV format: $fmt")
            }
        }
        return
    }

    if (-not $subcmd) {
        if (-not $wordToComplete.StartsWith('-')) {
            foreach ($cmd in $commands) {
                if ($cmd.Name -like "$wordToComplete*") {
                    [System.Management.Automation.CompletionResult]::new($cmd.Name, $cmd.Name, 'ParameterValue', $cmd.Tip)
                }
            }
        }
        foreach ($flag in $globalFlags) {
            if ($flag -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($flag, $flag, 'ParameterName', $flag)
            }
        }
        return
    }

    foreach ($flag in $subFlags[$subcmd]) {
        if ($flag -like "$wordToComplete*") {
            [System.Management.Automation.CompletionResult]::new($flag, $flag, 'ParameterName', $flag)
        }
    }
}
