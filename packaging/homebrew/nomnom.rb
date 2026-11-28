class Nomnom < Formula
  desc "Inference engine for Apple Silicon"
  homepage "https://github.com/pinklabshq/nomnom"
  url "https://github.com/pinklabshq/nomnom/releases/download/v0.2.0/nomnom-darwin-arm64.tar.gz"
  sha256 "67d43591acfb1a91be7608d9ec9ec60a937d189950a23e6e6e2f559e10af4fa2"
  version "0.2.0"
  # PolyForm Noncommercial 1.0.0; not an SPDX identifier.
  license :cannot_represent

  depends_on arch: :arm64
  depends_on macos: ">= :sequoia"

  def install
    bin.install "nomnom"
    lib.install "libnomnom.a"
    include.install "include/nomnom"
  end

  test do
    assert_match "nomnom 0.2.0", shell_output("#{bin}/nomnom --version")
  end
end
