#!/usr/bin/env node
"use strict";

const { spawnSync } = require("node:child_process");
const { ensureBinary } = require("../lib/download");

(async () => {
  const binary = await ensureBinary();
  const result = spawnSync(binary, process.argv.slice(2), { stdio: "inherit" });
  if (result.error) throw result.error;
  process.exit(result.status === null ? 1 : result.status);
})().catch((error) => {
  console.error(`nomnom: ${error.message}`);
  console.error("nomnom: download the release manually from https://github.com/pinklabshq/nomnom/releases");
  process.exit(1);
});
