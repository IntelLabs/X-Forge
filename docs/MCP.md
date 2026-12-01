# X-Forge as an MCP server

`x-forge-mcp` exposes X-Forge to VS Code's GitHub Copilot and any other
[MCP](https://modelcontextprotocol.io/) client. Each tool runs the same `x-forge-skill` or
`x-forge` command a person would, so correctness and speedup are judged by the same gates as
on the command line.

Install on the machine with the GPU: `pip install 'x-forge[mcp]'`.

## VS Code

Put this in `.vscode/mcp.json` (see [VS Code's MCP docs](https://code.visualstudio.com/docs/copilot/customization/mcp-servers)):

```json
{
  "servers": {
    "x-forge": {
      "type": "stdio",
      "command": "x-forge-mcp",
      "env": { "X_FORGE_DEVICE": "xpu" }
    }
  }
}
```

Open Copilot Chat in agent mode and enable the `x-forge` tools. For example: *"Optimize
`gemm.py` with x-forge, then show me the patch."* The same server works with the Copilot CLI
(`copilot mcp`, or `--additional-mcp-config @mcp.json`).

## Tools

| Tool | What it does | Runs |
|---|---|---|
| `analyze_kernel` | AST analysis of a PyTorch reference | at once |
| `validate_kernel` | static validation of a kernel file or directory | at once |
| `benchmark_kernel` | correctness and speedup of an optimized kernel against its baseline | at once |
| `query_knowledge_base` | patterns and constraints for a DSL and device, filtered by words and stage | at once |
| `optimize_kernel` | the kernel optimization loop (`engine`: copilot, claude, codex, dspy, dspy-agent) | job |
| `profile_model` | `x-forge run --analyze-only`: capture the model and rank its kernels | job |
| `optimize_model` | `x-forge run`: the end-to-end pipeline; `options` maps `x-forge run` flags to values | job |
| `job_status`, `list_jobs`, `cancel_job` | poll a job, list jobs, stop a job and all it started | |

Jobs return a `job_id` immediately. `job_status` gives the state (`running`, `succeeded`,
`failed`, `cancelled`), elapsed time, the log tail and the log file. A finished
`optimize_kernel` job's `result` holds `success`, `speedup`, `optimized_file` and a unified
`patch` against the input; `optimize_model`'s lists the run directory's patches and manifests.
Logs are in `$X_FORGE_MCP_LOGS` (default `~/.cache/x-forge/mcp`).

A kernel is returned only if the engine's trial gates accepted it: correct, and not slower than
the baseline. A job that finishes with no such kernel is `failed`.

## Remote GPUs

Run the server where the GPU is, or keep it on the laptop and set
`X_FORGE_MCP_REMOTE="ssh gpu-box"`. Every child command is then run as
`ssh gpu-box 'cd <dir> && x-forge-skill ...'`; `x-forge` must be on that host's `PATH`, and the
paths you give the tools must name the same files there (a shared filesystem). Cancelling a job
(or a tool timing out) stops the process tree on that host too: the remote shell records its pid
in the job's log directory and `python3 -m x_forge.procs <pid>` is run there, so `python3` with
X-Forge installed must be on the remote `PATH`.

```json
{ "servers": { "x-forge": { "type": "stdio", "command": "x-forge-mcp",
    "env": { "X_FORGE_MCP_REMOTE": "ssh gpu-box" } } } }
```

## Environment

| Variable | Meaning |
|---|---|
| `X_FORGE_MCP_REMOTE` | command prefix that runs the tools on another host |
| `X_FORGE_MCP_TIMEOUT` | seconds the at-once tools may run (default 1800) |
| `X_FORGE_MCP_LOGS` | job log directory |
| `X_FORGE_MCP_TRANSPORT` | `stdio` (default), or what the SDK supports, such as `streamable-http` |

The server starts no job that your client did not ask for, and passes its own environment to the
tools, so credentials and enterprise policy are those of the user who started it. The `copilot`
engine and Copilot's own MCP policy apply as described in [KERNEL.md](KERNEL.md#engines).
