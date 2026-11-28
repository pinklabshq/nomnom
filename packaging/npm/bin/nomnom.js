#!/usr/bin/env node
"use strict";

const path = require("node:path");
const fs = require("node:fs");
const { spawnSync } = require("node:child_process");

const binary = path.join(__dirname, "..", "vendor", "nomnom");
if (!fs.existsSync(binary)) {
  console.error("nomnom: the binary is missing; run `npm rebuild @pinklabshq/nomnom`");
  process.exit(1);
}
const result = spawnSync(binary, process.argv.slice(2), { stdio: "inherit" });

if (result.error) {
  console.error(`nomnom: ${result.error.message}`);
  process.exit(1);
}
process.exit(result.status === null ? 1 : result.status);
