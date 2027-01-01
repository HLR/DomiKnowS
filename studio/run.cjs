#!/usr/bin/env node
const { spawnSync } = require("node:child_process");
const { existsSync } = require("node:fs");
const { join } = require("node:path");
const windows = process.platform === "win32";
const packaged = join(__dirname, "embodied_agent_studio", "__init__.py");
const script = existsSync(packaged) ? packaged : join(__dirname, "run.py");
const python = join(__dirname, "..", windows ? ".venv/Scripts/python.exe" : ".venv/bin/python");
const commands = windows ? ["python", "py"] : ["python3", "python"];
if (script !== packaged && existsSync(python)) commands.unshift(python);
for (const command of commands) {
  const result = spawnSync(command, [script, ...process.argv.slice(2)], { stdio: "inherit" });
  if (result.error?.code === "ENOENT") continue;
  if (result.error) throw result.error;
  process.exit(result.status ?? 1);
}
console.error("Install standalone Python 3.12+ to run Studio.");
process.exit(1);
