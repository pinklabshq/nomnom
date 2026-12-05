class Nomnom < Formula
  desc "Inference engine for Apple Silicon"
  homepage "https://github.com/pinklabshq/nomnom"
  url "https://github.com/pinklabshq/nomnom/releases/download/v0.3.1/nomnom-darwin-arm64.tar.gz"
  sha256 "c8fe5873c643b905e087eb33307833fed0da7d6d2b4516129fb3dc98813b7c0e"
  version "0.3.1"
  license "MIT"

  depends_on arch: :arm64
  depends_on macos: :sequoia

  def install
    bin.install "nomnom"
    lib.install "libnomnom.a"
    include.install "include/nomnom"
  end

  test do
    assert_match "nomnom 0.3.1", shell_output("#{bin}/nomnom --version")
  end
end
