#!/usr/bin/env node
"use strict";

const crypto = require("node:crypto");
const fs = require("node:fs");
const https = require("node:https");
const path = require("node:path");
const { execFileSync } = require("node:child_process");

const pkg = require("./package.json");
const ASSET = "nomnom-darwin-arm64.tar.gz";
const RELEASE = `https://github.com/pinklabshq/nomnom/releases/download/v${pkg.version}/${ASSET}`;
const vendor = path.join(__dirname, "vendor");
const binary = path.join(vendor, "nomnom");
const marker = path.join(vendor, ".version");

function fail(message) {
  console.error(`nomnom: ${message}`);
  process.exit(1);
}

function download(url, dest, redirects = 0) {
  return new Promise((resolve, reject) => {
    const request = https.get(url, { headers: { "user-agent": "nomnom-npm" } }, (response) => {
      if (response.statusCode >= 300 && response.statusCode < 400 && response.headers.location) {
        response.resume();
        if (redirects >= 5) return reject(new Error("too many redirects"));
        const next = new URL(response.headers.location, url).toString();
        return download(next, dest, redirects + 1).then(resolve, reject);
      }
      if (response.statusCode !== 200) {
        response.resume();
        return reject(new Error(`HTTP ${response.statusCode} for ${url}`));
      }
      const out = fs.createWriteStream(dest);
      response.pipe(out);
      out.on("finish", () => out.close(resolve));
      out.on("error", reject);
    });
    request.on("error", reject);
    request.setTimeout(60000, () => request.destroy(new Error("timeout")));
  });
}

async function main() {
  if (process.platform !== "darwin" || process.arch !== "arm64") {
    fail("this package ships a macOS arm64 binary; use an Apple Silicon Mac");
  }
  if (fs.existsSync(binary) && fs.existsSync(marker) && fs.readFileSync(marker, "utf8").trim() === pkg.version) {
    return;
  }

  const expected = require("./checksums.json")[ASSET];
  if (!expected || expected === "__SHA256__") fail("the package has no checksum for the release asset");

  fs.mkdirSync(vendor, { recursive: true });
  const archive = path.join(vendor, ".download.tgz");
  console.log(`nomnom: downloading ${RELEASE}`);
  await download(RELEASE, archive);

  const actual = crypto.createHash("sha256").update(fs.readFileSync(archive)).digest("hex");
  if (actual !== expected) {
    fs.rmSync(archive, { force: true });
    fail(`checksum mismatch for ${ASSET}`);
  }

  execFileSync("tar", ["-xzf", archive, "-C", vendor, "--strip-components=1"], { stdio: "inherit" });
  fs.chmodSync(binary, 0o755);
  fs.writeFileSync(marker, `${pkg.version}\n`);
  fs.rmSync(archive, { force: true });
}

main().catch((error) => {
  console.error(`nomnom: install failed: ${error.message}`);
  console.error(`nomnom: download the release manually from https://github.com/pinklabshq/nomnom/releases`);
  process.exit(1);
});
