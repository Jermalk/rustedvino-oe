# rv-pull (beta)

Downloads a model from Hugging Face into a RustedVINO model folder. `rv pull` runs it; it also
works on its own. Like `rv`, it never links OpenVINO.

**Beta.** rv-pull is a separate helper binary. The Linux release bundle ships it next to `rv`;
from source, `cargo build --release -p rv-pull` builds it. `rv` looks for it next to its own
executable first, then on `PATH`. Without it, `rv pull` says so in one line ("needs the rv-pull
beta helper next to rv or on PATH; it ships in the Linux bundle") and exits 127.

```
rv pull qwen3-0.6b                  # a curated name (rv-pull --list)
rv pull OpenVINO/Qwen3-1.7B-int8-ov # any public org/repo (a "not curated" note is printed)
rv-pull qwen3-0.6b --dest /models/qwen3-0.6b-int4-ov
```

- **Resume needs no flag.** Rerun the same command: verified files are skipped, `.part` files
  continue with an HTTP `Range` request, and one line says what resumed. The first run pins the
  commit in `<dest>/.rv-pull.json` (written with fsync + rename), so a branch that moves between
  runs cannot mix revisions; a different `--revision` into the same folder is refused (exit 2), and
  so is a catalog pin that names another commit than the folder's (see below). A
  damaged or missing manifest in a folder rv-pull made is not a dead end: every file on disk is
  re-checked and `.part` files resume. Recovery re-pins the folder to the revision's *current* commit: files are
  checked against today's listing, and files that only the old commit had may remain in the folder.
- **Every file is verified** before it is renamed into place: LFS files against Hugging Face's
  sha256, the small ones against their git blob sha1 (`blobId`), size only when the Hub lists
  neither. A mismatch deletes the bad copy.
- One pull per folder at a time: `<dest>/.rv-pull.lock` is locked for the run; a second pull into
  the same folder exits 2. On a filesystem without file locks (some NFS/FUSE mounts) the pull says so in
  one note and goes on unprotected.
- Ctrl-C, SIGTERM and SIGHUP stop cleanly (exit 7, the rerun line). A second Ctrl-C exits at once
  (still resumable); repeated SIGTERM/SIGHUP are ignored, because a signal to the whole `rv pull`
  process group (`timeout`, a systemd stop, a closed terminal) arrives twice.
- Connection drops and stalls (no data for 30 s) are retried 5 times per file with backoff (1, 2,
  4, 8, 16 s); HTTP 429 waits the server's `Retry-After` (10 s without one), a 5xx its
  `Retry-After` when it sends one, else the backoff, and no wait is longer than 60 s. The count
  resets whenever a retry made progress. The file-list requests retry 429 and 5xx with the
  backoff only.
- Free space is checked before the start (download size + 256 MiB).
- Proxies come from the environment (ureq's rules): the first of `ALL_PROXY`, `HTTPS_PROXY`,
  `HTTP_PROXY` (each also in lower case) that is set and parses is used for every request,
  whatever the URL's scheme; http:// and https:// proxies work. `NO_PROXY` / `no_proxy` lists
  hosts that bypass it (`host`, `.host`, `*.host`, `*`). Socks proxies are not supported: a
  socks:// value in the first variable that is set is not used, and it hides the later ones.
  `HF_ENDPOINT` points it at a mirror. No token is used: private and gated repos are refused with
  a plain message.
- A destination that exists, is not empty and was not made by `rv-pull` is taken over only with
  consent. rv-pull first fetches the listing and checks every listed file already there, then
  asks once on a terminal: "<folder> exists and was not made by rv-pull: N match Hugging Face, M
  will be replaced, K to download — take over? Files that match Hugging Face are kept, others are
  replaced. [y/N]".
  `--force` (also `rv pull --force`) skips the question and prints the same counts. Without a
  terminal and without `--force` it is refused (exit 2, the message names `--force`). If **no**
  listed file matches, the folder holds something else: refused even with `--force` (exit 2).
  Ctrl-C at the question is the same as answering no: the folder is left untouched (exit 2).
  Before asking, rv-pull hashes every listed file already in the folder that has the right size
  (a large folder can take a minute); a same-size copy found different is not hashed again.
  Taking over keeps the matching files, replaces mismatched or missing ones (a mismatched copy
  stays until its verified replacement is renamed over it), and **never deletes** a file the
  listing does not name (one note line lists them). A `<file>.part` already in such a folder is
  not rv-pull's: the takeover is refused naming it, so it is never resumed or deleted.
  `rv pull --yes` only answers the `rv add` offer; it does not imply `--force`. `--force` does not
  override a folder holding another repo's pull or another commit.
- Nothing is written through a symbolic link inside the model folder: a linked subdirectory on a
  listed file's path is refused (exit 2, naming the link); a link at a `.part` or a final file
  name is removed (only the link, never its target) and replaced by a real file. The model folder
  itself may be a link. The check runs before the pull and again right before each directory is
  created and each file is renamed into place, so a link planted while the pull runs is caught
  (a file refused right before its rename stays as its `.part` in the real directory: put that
  directory back and the same command resumes);
  a window of microseconds between that check and the system call remains (closing it needs
  directory-relative system calls, planned after the beta).
- The free-space check counts a same-size copy that a takeover found different at its full
  size: it stays on disk until its replacement is renamed over it.

## Your own catalog entries (`rv-pull-catalog.json`)

Put a file named `rv-pull-catalog.json` next to the server's config file (the one `rv` uses:
`$RUSTEDVINO_CONFIG`, else `config.json` next to `rv`, else the platform default). `rv pull` finds it there and passes it on as `--catalog-file`; rv-pull run on its own
takes `--catalog-file FILE`, or looks next to `$RUSTEDVINO_CONFIG`. rv-pull never reads the
server config itself. The format is the built-in catalog's (`catalog.json` in this crate):

```json
{
  "version": 1,
  "models": [
    {
      "id": "my-qwen",
      "repo": "OpenVINO/Qwen3-1.7B-int8-ov",
      "folder": "my-qwen3-1.7b-int8",
      "kind": "text_gen",
      "size_gb": 2,
      "licence": "apache-2.0",
      "about": "Qwen3 1.7B, int8 (Intel's OpenVINO build), not in the built-in catalog"
    }
  ]
}
```

`id`, `repo`, `kind`, `size_gb` and `licence` are required; `folder` (default: the repo's name),
`revision` and `about` are optional. Any other key, at the top level or in an entry, is ignored with one
`warning:` line on stderr naming the key, the entry and the file (or "the built-in catalog", or
the `--catalog-url`), so a catalog written for a newer rv-pull still loads. The warnings are not
printed under `--resolve` (rv's machine call, followed by the pull, which prints them).
`"version"` stays `1`: a catalog with any other version is refused, because a version bump is
reserved for a change an older rv-pull would get wrong.

**Revision pin.** `revision` is a full commit sha (exactly 40 lower-case hex characters; anything
else is refused when the catalog is read). A name that resolves to an entry with a `revision`
pulls that commit, not whatever `main` is today; without one, `main`. Every built-in entry
carries one (a unit test enforces it): the commit chosen for the catalog. `--revision` on the command
line overrides the pin; when the commit it gives is not the pinned one, one `note:` line says the
download is not the curated one. `--list` shows the pin's first 8 characters in its REVISION
column (`-` when unpinned); `--resolve` carries it in full. The pin and the folder's own commit
(the manifest's) meet in the resume rule above: a folder that holds another commit than the pin
(or the `--revision`) asks for is refused (exit 2), never mixed; a folder pulled from `main` when
`main` was the pinned commit simply resumes. When the pin is what the folder disagrees with
(after a pin bump, or an earlier `--revision` override), the refusal says so — "the catalog pins
commit Y for <id>" — and first names the command that continues the folder's own pull (the same
command plus `--revision` with what the folder was started with), then how to start over at the
pin (remove the folder, then the same command), and, alone, the command that pulls the pin into
another folder (it repeats the catalog flags given, so an entry that only a `--catalog-file` or
`--catalog-url` catalog lists still gets its pin). A full commit sha (a pin, a typed sha, a
folder's commit) that the Hub answers with another commit is refused with exit 3 (rerunning does
not help), and so is a pinned commit the Hub does not have (a rewritten history), or a file of
it the Hub no longer serves. These refusals are worded by where the commit came from, and never
name a `--revision` you did not type. For a pin (and for the folder's own commit) the message
names the command that solves it: the same command plus `--revision main` for the repo's current
`main` (not the curated commit; any earlier pull in the folder must be removed first, or kept
with the revision it was started with), or a newer pin. For a `--revision` you typed, it says to
check that revision or pull another one. When `HF_ENDPOINT` points at a mirror, the message names
the mirror's host (never credentials) and offers clearing the setting. A 404 that does not say
the revision is missing (a mirror lacking the repo) names the repo, not another revision. Under
`rv pull` the command named is the `rv pull` one.

- An entry whose `id` is also a built-in one replaces it; one `note:` line names the ids it
  replaced. The others are added. Your entries also win when a name is given as `org/repo`: a
  repo that both a built-in and one of your entries point at resolves to yours.
- `id` must be a plain short name (letters, digits, `-`, `_`, `.`), `size_gb` a non-negative
  number (the approximate download size in GB, as `--list` shows it; the `2` above is an example
  value), and no text field may hold control characters (the same rules apply to a
  `--catalog-url` catalog).
- `--list` marks your entries `[user]` (the `--list --json` output keeps the catalog format,
  without marks; `rv pull --list --json` passes `--json` on). `--list` takes no NAME (exit 2).
- With `--catalog-url`, your entries go on top of that catalog instead of the built-in one.
- A file that is not valid (bad JSON, a version other than 1, duplicate id, bad repo or folder
  name, a revision that is not a full commit sha) stops rv-pull with exit 2 and one sentence
  naming the file and the problem. A `--catalog-file` that
  does not exist is the same error; a missing `rv-pull-catalog.json` next to the config is
  simply not used.

## Exit codes (the `rv` ↔ `rv-pull` contract)

Both crates unit-test their constants against this table.

| code | name | meaning | rerun resumes |
|---|---|---|---|
| 0 | ok | every file present and verified | — |
| 2 | usage | bad arguments, or a destination the download will not write into | no |
| 3 | not-found | unknown name; repo missing, private or gated; bad revision (or the Hub answers a commit with another one); a pinned commit the Hub no longer has | no |
| 4 | network | network trouble outlasted the retries; downloaded bytes are kept | yes |
| 5 | verify | a file did not match its sha256 / size; the bad copy was deleted | yes (starts that file over) |
| 6 | disk | local disk trouble: not enough free space (before the start or while writing), or a write/read the OS refused (permissions, read-only disk) | after freeing space: yes; other errors: fix the cause first (no rerun hint) |
| 7 | interrupted | Ctrl-C / SIGTERM / SIGHUP; a second Ctrl-C exits at once | yes |

## Interface with `rv`

- `rv-pull --resolve NAME` prints one JSON line: `name`, `repo`, `folder`, `curated`, `kind`,
  `licence`, `revision` (the catalog entry's pinned commit, or `null`; a `--revision` on the
  command line is not reflected). `rv pull` reads only `folder` and ignores the other keys (and
  the `add_args` of an older rv-pull). `rv pull` uses `folder` to pick `<models_dir>/<folder>`, and suggests (or runs)
  `rv add <folder>` after the download.
- When `rv-pull-catalog.json` sits next to the config, every call gets `--catalog-file <it>`
  (`--list`, `--resolve` and the download), so all three see the same entries.
- `rv pull` then runs `rv-pull NAME --dest <models_dir>/<folder> [--revision R]` with
  `RV_PULL_RERUN=<the command the user typed>`; rv-pull prints that command in its "rerun …" line,
  and only when rerunning will help. The `--resolve` call carries the same variable, so its
  messages name rv commands too (an unknown name points to `rv pull --list`, standalone to
  `rv-pull --list`).
- Text from the network (file names, server messages) is printed with control characters escaped.
- `rv list` reads `<folder>/.rv-pull.json`: a manifest that is not `"complete": true` (or cannot be
  read) marks the folder "incomplete — rerun `rv pull <repo>`"; it adds the `--revision` the pull
  was started with, unless that was `main` or a full commit sha (`requested_revision` equal to
  the manifest's `sha`: a catalog pin or a typed sha), so an ordinary interrupted curated pull
  gets the bare command. If the catalog's pin has moved on since, the bare rerun is refused with
  a message naming the command that continues the folder. `rv list --json` lists such folders in
  `on_disk_incomplete` (a subset of `on_disk`). rv reads only `repo`, `requested_revision`,
  `sha` and `complete`.
  Registered models whose folder is half-pulled carry the same mark in the POLICY column.
- A helper killed by a signal (exit 128+n) gets rv's "killed (signal n)" and rerun lines.

## Tuning (tests, slow links)

`RV_PULL_STALL_SECS` (default 30), `RV_PULL_RETRIES` (5), `RV_PULL_BACKOFF_MS` (1000),
`RV_PULL_POLL_MS` (200: how often a wait for data checks for a stop request; 10–60000).
