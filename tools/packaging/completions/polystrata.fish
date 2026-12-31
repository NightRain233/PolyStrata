# Fish completion for polystrata

set -l __polystrata_commands setup serve chat benchmark claude codex opencode doctor update

# Subcommands
complete -c polystrata -n "not __fish_seen_subcommand_from $__polystrata_commands" -a setup -d "Download and configure a model"
complete -c polystrata -n "not __fish_seen_subcommand_from $__polystrata_commands" -a serve -d "Serve an installed model or local GGUF"
complete -c polystrata -n "not __fish_seen_subcommand_from $__polystrata_commands" -a chat -d "Start an interactive chat session"
complete -c polystrata -n "not __fish_seen_subcommand_from $__polystrata_commands" -a benchmark -d "Run speed, memory, and cache benchmarks"
complete -c polystrata -n "not __fish_seen_subcommand_from $__polystrata_commands" -a claude -d "Configure or connect Claude Code"
complete -c polystrata -n "not __fish_seen_subcommand_from $__polystrata_commands" -a codex -d "Configure or connect Codex CLI"
complete -c polystrata -n "not __fish_seen_subcommand_from $__polystrata_commands" -a opencode -d "Configure or connect OpenCode"
complete -c polystrata -n "not __fish_seen_subcommand_from $__polystrata_commands" -a doctor -d "Inspect local PolyStrata environment"
complete -c polystrata -n "not __fish_seen_subcommand_from $__polystrata_commands" -a update -d "Check for or install PolyStrata updates"

# Global and shared flags
complete -c polystrata -l list-models -d "List installed models and active model"
complete -c polystrata -l model -r -d "Model name or substring"
complete -c polystrata -l port -r -d "Server port"
complete -c polystrata -l url -r -d "Server or release base URL"
complete -c polystrata -l api-key -r -d "API key for the PolyStrata server"
complete -c polystrata -l version -d "Show PolyStrata version"
complete -c polystrata -l json -d "Emit JSON output or write JSON report"
complete -c polystrata -l dry-run -d "Preview actions without making changes"
complete -c polystrata -l check -d "Check status or updates without modifying files"
complete -c polystrata -s h -l help -d "Show help message"

# Command-specific flags
complete -c polystrata -n "__fish_seen_subcommand_from setup" -l family -r -d "Model family"
complete -c polystrata -n "__fish_seen_subcommand_from setup" -l yes -d "Accept recommended defaults"
complete -c polystrata -n "__fish_seen_subcommand_from setup" -l gguf-dir -r -d "Local GGUF folder"
complete -c polystrata -n "__fish_seen_subcommand_from setup" -l models-dir -r -d "Model download folder"
complete -c polystrata -n "__fish_seen_subcommand_from setup" -l data-dir -r -d "Base data folder"
complete -c polystrata -n "__fish_seen_subcommand_from setup serve" -l context -r -d "Context window length"
complete -c polystrata -n "__fish_seen_subcommand_from setup" -l vision -r -a "yes no gpu cpu" -d "Image support mode"
complete -c polystrata -n "__fish_seen_subcommand_from setup" -l no-start -d "Configure without starting server"
complete -c polystrata -n "__fish_seen_subcommand_from setup serve" -l host -r -d "Listen address"
complete -c polystrata -n "__fish_seen_subcommand_from serve" -l gpu -r -d "Single GPU index"
complete -c polystrata -n "__fish_seen_subcommand_from serve" -l gpus -r -d "GPU indices or all"
complete -c polystrata -n "__fish_seen_subcommand_from serve" -l kv -r -a "fp16 q8_0 q4_0" -d "KV cache format"
complete -c polystrata -n "__fish_seen_subcommand_from serve" -l mmproj -r -d "Vision projector GGUF path"
complete -c polystrata -n "__fish_seen_subcommand_from serve" -l draft -r -d "Draft model GGUF path"
complete -c polystrata -n "__fish_seen_subcommand_from serve" -l no-draft -d "Disable draft model"
complete -c polystrata -n "__fish_seen_subcommand_from chat" -l think -r -a "none low medium high" -d "Reasoning effort level"
complete -c polystrata -n "__fish_seen_subcommand_from chat benchmark" -l max-tokens -r -d "Maximum output tokens"
complete -c polystrata -n "__fish_seen_subcommand_from benchmark" -l prompt-tokens -r -d "Comma-separated prompt token sizes"
