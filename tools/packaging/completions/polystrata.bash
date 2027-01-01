# Bash completion for polystrata

_polystrata_completions() {
  local cur prev
  cur="${COMP_WORDS[COMP_CWORD]}"
  prev=""
  if [ "$COMP_CWORD" -gt 0 ]; then
    prev="${COMP_WORDS[COMP_CWORD - 1]}"
  fi

  local commands="setup serve stop status chat benchmark tune claude codex opencode doctor update"
  local global_flags="--list-models --model --port --url --api-key --version --json --dry-run --check --help"
  local setup_flags="--family --model --yes --gguf-dir --models-dir --data-dir --context --vision -d --daemon --no-start --check --host --port --api-key --help"
  local serve_flags="--model --port --host --api-key --context --gpu --gpus --kv --mmproj --draft --no-draft -d --daemon --timeout --dry-run --json --help"
  local stop_flags="--port --all --json --help"
  local status_flags="--port --api-key --json --help"
  local chat_flags="--model --port --url --api-key --think --max-tokens --help"
  local benchmark_flags="--model --port --url --api-key --max-tokens --prompt-tokens --markdown --json --help"
  local tune_flags="--fast --preset --mode --goal --model-name --config --probe-only --dry-run --json --help"
  local connect_flags="--model --port --url --api-key --no-auto-start --dry-run --json --help"
  local doctor_flags="--url --port --json --help"
  local update_flags="--check --dry-run --version --url --json --help"

  local subcmd=""
  local i
  for ((i = 1; i < COMP_CWORD; i++)); do
    case "${COMP_WORDS[i]}" in
      setup|serve|stop|status|chat|benchmark|tune|claude|codex|opencode|doctor|update)
        subcmd="${COMP_WORDS[i]}"
        break
        ;;
    esac
  done

  case "$prev" in
    --family)
      COMPREPLY=( $(compgen -W "qwen4 qwen4-gsq qwen36 gemma4 lfm25 glm deepseek flint clover ornith tiel minicpmv minicpmo nemochonk muse kolibri inkling groot" -- "$cur") )
      return 0
      ;;
    --preset)
      COMPREPLY=( $(compgen -W "lossless balanced max-speed" -- "$cur") )
      return 0
      ;;
    --mode)
      COMPREPLY=( $(compgen -W "fast balanced full" -- "$cur") )
      return 0
      ;;
    --goal)
      COMPREPLY=( $(compgen -W "agent balanced decode prefill" -- "$cur") )
      return 0
      ;;
    --think)
      COMPREPLY=( $(compgen -W "none low medium high" -- "$cur") )
      return 0
      ;;
    --vision)
      COMPREPLY=( $(compgen -W "yes no gpu cpu" -- "$cur") )
      return 0
      ;;
    --kv)
      COMPREPLY=( $(compgen -W "fp16 q8_0 q4_0" -- "$cur") )
      return 0
      ;;
    --gguf-dir|--models-dir|--data-dir)
      COMPREPLY=( $(compgen -d -- "$cur") )
      return 0
      ;;
    --mmproj|--draft|--config)
      COMPREPLY=( $(compgen -f -- "$cur") )
      return 0
      ;;
    --json)
      if [ "$subcmd" = "benchmark" ]; then
        COMPREPLY=( $(compgen -f -- "$cur") )
        return 0
      fi
      ;;
    --model|--model-name|--context|--host|--gpu|--gpus|--port|--url|--api-key|--timeout|--max-tokens|--prompt-tokens)
      return 0
      ;;
  esac

  if [ -z "$subcmd" ]; then
    if [[ "$cur" == -* ]]; then
      COMPREPLY=( $(compgen -W "$global_flags" -- "$cur") )
    else
      COMPREPLY=( $(compgen -W "$commands $global_flags" -- "$cur") )
    fi
    return 0
  fi

  case "$subcmd" in
    setup)
      COMPREPLY=( $(compgen -W "$setup_flags" -- "$cur") )
      ;;
    serve)
      COMPREPLY=( $(compgen -W "$serve_flags" -- "$cur") )
      ;;
    stop)
      COMPREPLY=( $(compgen -W "$stop_flags" -- "$cur") )
      ;;
    status)
      COMPREPLY=( $(compgen -W "$status_flags" -- "$cur") )
      ;;
    chat)
      COMPREPLY=( $(compgen -W "$chat_flags" -- "$cur") )
      ;;
    benchmark)
      COMPREPLY=( $(compgen -W "$benchmark_flags" -- "$cur") )
      ;;
    tune)
      COMPREPLY=( $(compgen -W "$tune_flags" -- "$cur") )
      ;;
    claude|codex|opencode)
      COMPREPLY=( $(compgen -W "$connect_flags" -- "$cur") )
      ;;
    doctor)
      COMPREPLY=( $(compgen -W "$doctor_flags" -- "$cur") )
      ;;
    update)
      COMPREPLY=( $(compgen -W "$update_flags" -- "$cur") )
      ;;
    *)
      COMPREPLY=( $(compgen -W "$global_flags" -- "$cur") )
      ;;
  esac
}

complete -F _polystrata_completions polystrata
