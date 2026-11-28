# llmdex

[![CI](https://github.com/anetrebskii/llmdex/actions/workflows/ci.yml/badge.svg)](https://github.com/anetrebskii/llmdex/actions/workflows/ci.yml)

Local semantic search for your projects. No API keys, no cloud — everything runs on your machine.

> **"How does auth work?"**
>
> | | Without llmdex | With llmdex |
> |---|---|---|
> | Time | ~2 min | **~20 sec** |
> | Cost (implementation task) | ~$1.20 | **~$0.50** |
> | Cost (explanation task) | ~$0.25 | **~$0.10** |
>
> *Real benchmarks with Claude Code on a production codebase.*

llmdex indexes your project files across many languages (TypeScript, JavaScript, Python, Rust, Go, Java, C#, Dart, plus Markdown, JSON, YAML, and more) into a local vector database and lets you search by meaning, not just keywords. There's nothing to configure — it picks up every file type it knows how to parse automatically.

Inspired by the original idea and Python scripts of [@lnetrebskii](https://github.com/lnetrebskii).

## Install

```bash
# uv (recommended)
uv tool install git+https://github.com/anetrebskii/llmdex

# or pipx
pipx install git+https://github.com/anetrebskii/llmdex

# pin a specific version
uv tool install git+https://github.com/anetrebskii/llmdex@v0.1.0
```

Requires Python 3.10+.

## Quick start

```bash
# 1. Index your project
cd ~/my-project
llmdex index

# 2. Search
llmdex query "how does authentication work"
```

That's it. The first index downloads the embedding model once, about 490 MB, into `~/.llmdex/models`. Queries after that are instant.

### Using with Claude Code and Codex

```bash
# Add llmdex instructions to Claude Code and Codex (global — works in every project)
llmdex init global

# Or per-project only
llmdex init
```

This teaches Claude Code and Codex to use `llmdex` for semantic search automatically. See [Claude Code and Codex integration](#claude-code-and-codex-integration) for details.

## Commands

### `llmdex index` — Build the index

```bash
# Index current directory
llmdex index

# Index a specific project
llmdex index /path/to/project

# Assign tags while indexing (repeatable)
llmdex index /path/to/project -t project:foo -t type:code

# Leave paths out (repeatable). Stored with the index, so reindex keeps them.
llmdex index /path/to/project -x mcp/data -x '*.min.js'

# Split mode: also index each immediate subfolder as a separate child
# index, tagged folder:<name>. Lets you narrow queries to one subfolder.
llmdex index /path/to/project --split
```

#### Split indexing (`--split`)

For large directories (monorepos, doc sites) where one monolithic index returns noisy results. `--split` creates a root index **plus a separate child index per immediate subfolder** (depth 1). Each child inherits the parent's tags and gets an automatic `folder:<name>` tag so you can narrow queries to one subfolder:

```bash
llmdex index ~/docs --split -t project:docs

# Query everything under docs
llmdex query -t project:docs "authentication"

# Query only the api/ subfolder
llmdex query -t project:docs -t folder:api "authentication"
```

Behavior:
- Root index only contains files at the top level (no subfolder files — avoids duplication).
- Subfolders whose names start with a dot, subfolders in `SKIP_DIRS` (`node_modules`, `dist`, ...) and subfolders left out with `llmdex split --skip` are skipped. `.notula` is never indexed, at any depth.
- Subfolders with no matching files are skipped (no empty indexes).
- The repository's `.gitignore` applies inside subfolder indexes too.
- `llmdex reindex` on a split parent automatically re-splits, picks up new subfolders, and removes the indexes of subfolders that were deleted, emptied or left out.
- A split parent with no files of its own has no root index, which is not an error.
- `llmdex remove` on a split parent cascades and removes all children + their storage.

### `llmdex split` - An index per subfolder, or one index

Turns an indexed folder into a split project without writing `.claude/` files into it, leaves subfolders out of search, or goes back to one index. Subfolder indexes that are no longer used are removed at once; the next `llmdex reindex` builds the new ones.

```bash
# An index per subfolder, leaving Archive and scripts out of search
llmdex split ~/docs --skip Archive --skip scripts

# Every subfolder again (the skip list replaces the previous one)
llmdex split ~/docs

# One index for the whole folder
llmdex split ~/docs --off
```

### `llmdex add` — Register a project without indexing

Registers a directory (with optional tags) so a later `llmdex reindex` will build its index. Useful for scripting bulk setup.

```bash
llmdex add /path/to/project -t project:foo
```

### `llmdex reindex` — Re-index all registered projects

Rebuilds indexes for all previously registered projects, or only the indexes that hold the directories you pass. Re-indexing is incremental by default — only new, changed, and deleted files are reprocessed (use `-f` to force a full rebuild).

```bash
llmdex reindex

# Only the index that holds this folder: its own index, or the nearest indexed parent
llmdex reindex ~/docs/api

# Force a full rebuild (ignore change detection)
llmdex reindex -f
```

Skips directories that no longer exist on disk. Split parents automatically re-split their children. A running query server drops its cached copy of every index that was re-indexed, so the next query reads the new files.

### `llmdex model` - Download the embedding model

Indexing downloads the model the first time it needs it. This downloads it without indexing anything, printing "Downloading the model: 212 MB of 487 MB" as it goes, and resumes a partial download. When the download fails it prints an `Error:` line and exits with 1.

```bash
llmdex model
```

### `llmdex list` — List all indexed projects

```bash
llmdex list
```

### `llmdex remove` — Remove a project from the registry

```bash
llmdex remove /path/to/project
```

Indexes are stored centrally in `~/.llmdex/indexes/` — project directories stay clean.

**What gets indexed:**

llmdex automatically picks up every file type it knows how to parse — no `--extensions` flag needed.

- **Code**, chunked by structure (functions, classes, methods) via tree-sitter:
  `.ts` `.tsx` `.js` `.jsx` `.py` `.rs` `.go` `.java` `.cs` `.dart`
- **Markdown** (`.md`) — parsed by headings and sections
- **Text / config** — `.json` `.yaml` `.yml` `.toml` `.css` `.html` `.txt`, chunked by text boundaries

**What gets skipped:**
- `node_modules`, `.git`, `dist`, `build`, `.next`, `.venv`, `__pycache__`, and other common build/cache directories.
- Virtual environments, whatever they are called: any folder holding a `pyvenv.cfg`.
- Files ignored by `.gitignore`, including the `.gitignore` of a folder that is not a git repository at all.
- Paths matching `-x/--exclude`. A pattern with a slash is matched against the path from the index root (`mcp/data`, `docs/*/draft`), a pattern without one against any file or folder of that name at any depth (`fixtures`, `*.min.js`). The patterns are stored with the index; `llmdex reindex` keeps them, and a new `-x` replaces the list.

### `llmdex query` — Search the index

```bash
# Basic search
llmdex query "database connection setup"

# Search a specific project
llmdex query -d /path/to/project "error handling"

# Search across all indexed projects
llmdex query -a "API endpoints"

# Get more results (default: 10)
llmdex query -k 20 "API endpoints"

# Filter results to files under a folder prefix
llmdex query -f src/api "error handling"

# Compact output: file:lines only, no preview (for chaining / AI tools)
llmdex query -c "auth flow"
```

**Writing a query:**

- **Ask code in English**, whatever language you think in. Identifiers, comments and paths are English, and a question in another language drifts off them: "где создаётся сессия" comes back with the DbContext and test files, "where is the session created" puts the handler first. Notes are different: ask them in the language they are written in.
- Ask what the code does rather than for the file you expect: "where is the refresh token validated", not "AuthService".
- Test files are ranked below source, unless the question names tests, specs, mocks or fixtures. `-f src` narrows harder when you want nothing else.

**Output:**

```
Query: database connection setup
Top 5 results:

1. /Users/you/my-project/src/db/connection.ts:14-31
   14	export async function connectDatabase(config: DbConfig) {
   15	  const pool = new Pool({...

2. /Users/you/my-project/docs/setup.md:3-9
   3	## Database Configuration
   4	Set the following environment variables...
```

Results come best first and carry no number, in the output and in the `/query` JSON alike. The fused rank the search sorts by has no meaning outside one result list, and the embedding model gives no absolute measure of relevance -- a nonsense query scores as high as a real one, so there is nothing honest to print.

Each result is the file path, the line range and the chunk itself.

Two retrievers find the chunks -- embeddings by meaning, BM25 by the words themselves -- and their lists are fused by rank (RRF), which is what brings exact keyword hits up next to semantic ones. Across several indexes -- `-a`, or `-t` matching more than one -- they are searched as one collection: one vector list by similarity, which the shared model makes comparable everywhere, and one BM25 list scored against the chunk count, lengths and word frequencies of all those indexes together, so a method named in the question ranks the same whichever repository holds it.

You can also filter queries by tag (see below):

```bash
# Search only indexes tagged "backend"
llmdex query -t backend "database connection"

# Combine tags (AND logic — matches indexes with ALL specified tags)
llmdex query -t backend -t api "error handling"
```

### `llmdex tag` — Set tags on an indexed project

Tags let you organize indexes and filter queries across multiple projects.

```bash
# Set tags on the current directory
llmdex tag . backend api

# Set tags on a specific project
llmdex tag /path/to/project frontend react

# Show current tags for a project
llmdex tag /path/to/project

# Remove all tags
llmdex tag /path/to/project --clear
```

Tags replace any previously set tags (they are not additive). On a project indexed with `--split`, every subfolder gets the new tags too, each with its own `folder:<name>`.

### `llmdex describe` — Set or show an index description

Attach a human-readable description to an indexed folder. Descriptions show up in `llmdex catalog` and help Claude (or you) pick the right index for a given question.

```bash
# Set a description
llmdex describe /path/to/project Meeting notes and retros for the twinsai team

# Show current description
llmdex describe /path/to/project
```

You can also pass `-D` / `--description` when indexing or adding:

```bash
llmdex index . -t project:twinsai -D "Engineering docs and ADRs"
llmdex add .  -t project:twinsai -D "Engineering docs and ADRs"
```

### `llmdex catalog` — List all indexed projects with tags and descriptions

Use this for discovery: it shows every indexed folder together with its tags and description, so you can decide which index to query.

```bash
llmdex catalog
```

Output:

```text
/Users/you/twinsai
  tags: project:twinsai, type:docs
  description: Weekly syncs, retros, and ADRs
  subfolders (2):
    /Users/you/twinsai/meetings  [folder:meetings]
      description: Raw meeting notes
    /Users/you/twinsai/adrs  [folder:adrs]
```

### `llmdex tags` — List all tags

Shows all tags and which indexed directories have each tag.

```bash
llmdex tags
```

Output:

```text
  backend
    /Users/you/api-service
    /Users/you/worker

  frontend
    /Users/you/web-app
```

### `llmdex server` — Manage the background server

The query server starts automatically on first `llmdex query` call. It keeps the embedding model in memory so subsequent queries are fast.

```bash
# Start manually
llmdex server

# Custom port (default: 7392)
llmdex server -p 8080

# Custom inactivity timeout in seconds (default: 1800 = 30 min)
llmdex server -t 3600

# Stop the server
llmdex server --stop

# Restart the server
llmdex server --restart
```

The server shuts down automatically after 30 minutes of inactivity. After a package update, the server automatically restarts on the next command when it detects a version mismatch.

## Server HTTP API

The server exposes a local HTTP API on `127.0.0.1:7392`. You can use it directly with `curl`:

```bash
# Index a project
curl -s http://127.0.0.1:7392/index \
  -H "Content-Type: application/json" \
  -d '{"directory": "/path/to/project"}'

# Search
curl -s http://127.0.0.1:7392/query \
  -H "Content-Type: application/json" \
  -d '{"directory": "/path/to/project", "question": "auth flow", "top_k": 5}'

# Reload index after re-indexing
curl -s http://127.0.0.1:7392/invalidate \
  -H "Content-Type: application/json" \
  -d '{"directory": "/path/to/project"}'

# Health check
curl http://127.0.0.1:7392/health
```

## How it works

1. **Indexing** — Files are parsed into chunks using smart parsers (Markdown by headings, source code by structure via tree-sitter, config/text by boundaries). Each chunk is embedded into a vector using a small local model ([multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) by default — see [Advanced: changing the embedding model](#advanced-changing-the-embedding-model)). Vectors are stored in `~/.llmdex/indexes/`.

2. **Querying** — Your search query is embedded with the same model and compared against all stored vectors, and at the same time matched as keywords with BM25; the two rankings are fused (Reciprocal Rank Fusion). This means "how does login work" finds code about authentication even if the word "login" doesn't appear, and a query naming an identifier still finds that identifier.

3. **Server** — A lightweight HTTP server keeps the embedding model and indexes in memory between queries. It auto-starts on first query and auto-stops after 30 minutes of inactivity. You can also stop it manually with `llmdex server --stop`.

## Typical workflow

```bash
# First time: index the project
cd ~/my-project
llmdex index

# Search anytime
llmdex query "payment processing"
llmdex query "how are emails sent"
llmdex query -k 10 "error handling in API routes"

# After major code changes: re-index
llmdex index
```

## Claude Code and Codex integration

### `llmdex init` — Integrate with Claude Code and Codex

Writes instructions that teach the agent when and how to use `llmdex` for semantic search:

- **Claude Code** — writes `llmdex.md` and adds `@llmdex.md` to `CLAUDE.md`.
- **Codex** — Codex does not follow `@` imports, so the same instructions go inline into `AGENTS.md`, between `<!-- llmdex:begin -->` and `<!-- llmdex:end -->`. Each run replaces that block and leaves the rest of the file alone.

```bash
# Current project: .claude/CLAUDE.md and ./AGENTS.md (default)
llmdex init

# Globally: ~/.claude/CLAUDE.md and ~/.codex/AGENTS.md (or $CODEX_HOME/AGENTS.md)
llmdex init global
```

Global scope skips Codex when `~/.codex` (or `$CODEX_HOME`) does not exist.

**Cost optimization:** llmdex reduces Claude Code API costs by 50-60% on typical tasks. Instead of scanning dozens of files to find relevant code, Claude gets precise results from llmdex and spends tokens on the actual work. The savings scale with codebase size -- larger projects see bigger gains.

- **Project scope** (default) — instructions are tailored for single-project use
- **Global scope** — instructions include cross-project features (tags, `-a` flag)
- Running it again is safe — it detects the existing section and won't duplicate it
- Creates `.claude/` directory and `CLAUDE.md` if they don't exist

## Updating

```bash
# uv
uv tool install --force git+https://github.com/anetrebskii/llmdex

# pipx
pipx install --force git+https://github.com/anetrebskii/llmdex
```

Since 0.33 each index is one `index.npz` file instead of llama_index JSON stores. Queries skip indexes built by earlier versions until `llmdex reindex` converts them, and the conversion reuses their embeddings.

## Uninstall

```bash
# uv
uv tool uninstall llmdex

# pipx
pipx uninstall llmdex

# Remove all data (indexes + server PID)
rm -rf ~/.llmdex
```

## Advanced: changing the embedding model

By default llmdex embeds with `intfloat/multilingual-e5-small` — a compact multilingual model that handles non-English content (Russian, etc.) as well as code. Override it with the `LLMDEX_EMBED_MODEL` environment variable to use any Hugging Face model whose repository has an ONNX export in `onnx/model.onnx`:

```bash
# Higher quality, larger/slower (~1.1 GB)
LLMDEX_EMBED_MODEL=intfloat/multilingual-e5-base llmdex index <dir>

# Top multilingual quality, heaviest (~2.3 GB, more RAM)
LLMDEX_EMBED_MODEL=BAAI/bge-m3 llmdex index <dir>

# English-only, smallest/fastest
LLMDEX_EMBED_MODEL=BAAI/bge-small-en-v1.5 llmdex index <dir>
```

Notes:

- Set the variable for **both** indexing (`index` / `reindex`) and querying (`query`, server) — the query model must match the model an index was built with. Export it in your shell profile to make it permanent.
- e5 models (`*-e5-*`) need `query:` / `passage:` prefixes to perform well; llmdex applies these automatically.
- Changing the model makes existing indexes incompatible (different vectors/dimensions). Rebuild everything after switching:

```bash
llmdex reindex --force
```

## License

[MIT](LICENSE)
