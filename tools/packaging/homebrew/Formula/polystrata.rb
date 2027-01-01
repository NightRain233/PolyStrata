# Homebrew formula template published to https://github.com/simplexai-labs/homebrew-tap (branch: main).
class Polystrata < Formula
  desc "Run large mixture-of-experts models locally on Apple Silicon"
  homepage "https://github.com/simplexai-labs/PolyStrata"
  url "https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20/polystrata-macos-arm64.tar.gz"
  version "0.2.20"
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"
  license "MIT"

  depends_on :macos
  depends_on arch: :arm64

  def install
    libexec.install Dir["*"]
    bin.install_symlink libexec/"bin/polystrata"

    completions = libexec/"share/completions"
    if (completions/"polystrata.bash").exist?
      bash_completion.install completions/"polystrata.bash" => "polystrata"
    end
    if (completions/"_polystrata").exist?
      zsh_completion.install completions/"_polystrata"
    end
    if (completions/"polystrata.fish").exist?
      fish_completion.install completions/"polystrata.fish"
    end
  end

  def caveats
    <<~EOS
      PolyStrata is installed under:
        #{libexec}

      Quick start:
        polystrata setup --family qwen4 --yes -d  # download and start Qwen4 in background
        polystrata serve /path/to/model.gguf -d   # or serve a local GGUF directly
        polystrata claude                         # connect Claude Code (also: codex, opencode)

      Check status or stop anytime:
        polystrata status
        polystrata stop

      To upgrade PolyStrata, use Homebrew:
        brew upgrade polystrata
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/polystrata --version")
  end
end
