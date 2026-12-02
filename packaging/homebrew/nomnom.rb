class Nomnom < Formula
  desc "Inference engine for Apple Silicon"
  homepage "https://github.com/pinklabshq/nomnom"
  url "https://github.com/pinklabshq/nomnom/releases/download/v0.3.0/nomnom-darwin-arm64.tar.gz"
  sha256 "94127e4e7f4e798e6c288d531f2760ec4d4e74448f2a1d1b7b0c671026285dac"
  version "0.3.0"
  license "MIT"

  depends_on arch: :arm64
  depends_on macos: :sequoia

  def install
    bin.install "nomnom"
    lib.install "libnomnom.a"
    include.install "include/nomnom"
  end

  test do
    assert_match "nomnom 0.3.0", shell_output("#{bin}/nomnom --version")
  end
end
