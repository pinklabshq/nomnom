class Nomnom < Formula
  desc "Inference engine for Apple Silicon"
  homepage "https://github.com/pinklabshq/nomnom"
  url "https://github.com/pinklabshq/nomnom/releases/download/v0.2.1/nomnom-darwin-arm64.tar.gz"
  sha256 "43702d8d4a938b0d0f625c7062abc82941ccaa7f35c4ec4e29659c27d8445629"
  version "0.2.1"
  license "Elastic-2.0"

  depends_on arch: :arm64
  depends_on macos: :sequoia

  def install
    bin.install "nomnom"
    lib.install "libnomnom.a"
    include.install "include/nomnom"
  end

  test do
    assert_match "nomnom 0.2.0", shell_output("#{bin}/nomnom --version")
  end
end
