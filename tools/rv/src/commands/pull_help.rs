//! `rv pull --help` text. clap's `wrap_help` feature is off (it would add a crate), so clap prints
//! these lines as written: every line is wrapped by hand, and a test in `main.rs` keeps the
//! rendered help within [`WIDTH`] columns, parses every example with the real `rv` command line,
//! and pins the exit codes to the helper's contract table.
//!
//! rv-pull's tests compile this file too (`#[path]`, as `rv_side`) and check that it states the
//! same facts as `rv-pull --help`: keep it free of `use` and crate references.

/// The widest line the rendered help may have.
pub const WIDTH: usize = 100;

/// The line in `rv --help`'s command list, and the top of `rv pull -h`.
pub const ABOUT: &str = "(beta) download a model from Hugging Face into models_dir, then offer \
                         `rv add`";

/// The minimal user catalog shown under YOUR CATALOG.
pub const CATALOG_EXAMPLE: &str = concat!(
    "    {\"version\": 1, \"models\": [\n",
    "      {\"id\": \"qwen3-1.7b-int8\", \"repo\": \"OpenVINO/Qwen3-1.7B-int8-ov\", ",
    "\"kind\": \"text_gen\",\n",
    "       \"size_gb\": 2, \"licence\": \"apache-2.0\"}\n",
    "    ]}\n",
);

/// The top of `rv pull --help`, above the usage line.
pub const LONG_ABOUT: &str = concat!(
    "(beta) Download a model from Hugging Face into models_dir, then offer to register it.\n",
    "\n",
    "WHAT IT DOES\n",
    "  Downloads every file of one Hugging Face model repo, at one commit, into\n",
    "  <models_dir>/<folder>, checks each file against the Hub's hashes, then offers `rv add` to\n",
    "  register and load it. NAME is an id from the curated catalog (rv pull --list) or any\n",
    "  public org/repo; a repo that is not in the catalog prints a \"not curated\" note (its files\n",
    "  are checked, but nobody has checked that it runs on RustedVINO). A catalog id, or an\n",
    "  org/repo the catalog lists, pulls the commit its entry pins (--list shows it), not\n",
    "  whatever main is today. The download itself is done by the rv-pull helper (see BETA).",
);

/// Below the options in `rv pull --help`.
pub const AFTER_LONG_HELP: &str = concat!(
    "WHERE FILES GO\n",
    "  Into <models_dir>/<folder>. models_dir comes from the server config rv uses:\n",
    "  $RUSTEDVINO_CONFIG, else config.json next to rv, else the platform default\n",
    "  (/opt/rustedvino/config.json on Linux); `rv resolve` prints both. Without a readable\n",
    "  models_dir, rv pull stops (exit 2). <folder> is the catalog entry's \"folder\" (default: the\n",
    "  repo's name, the part after the /). Two files of the download's own go into the folder:\n",
    "  .rv-pull.json (the manifest: repo, pinned commit, file list, \"complete\") and .rv-pull.lock\n",
    "  (one pull per folder at a time: a second pull into it exits 2). `rv list` marks a folder\n",
    "  whose pull is not finished \"incomplete — rerun `rv pull <repo>`\"; it adds the --revision\n",
    "  the pull was started with, unless that was main or a full commit sha.\n",
    "\n",
    "AFTER THE DOWNLOAD\n",
    "  On a terminal, rv pull offers `rv add <folder>` and asks before registering and loading\n",
    "  the model. --yes registers and loads without asking;\n",
    "  --no-add only prints the `rv add` line. Without a terminal and without --yes it prints\n",
    "  the line. When the server does not answer, it prints the line to run once it does; a\n",
    "  folder already registered is left as it is (rv status <folder>). This step talks to the\n",
    "  server with --port and --admin-key.\n",
    "\n",
    "RESUME\n",
    "  No flag: rerun the same rv pull line. Verified files are skipped, <file>.part files\n",
    "  continue where they stopped, and one line says what resumed. A folder that is\n",
    "  already complete prints \"nothing to do\" without touching the network.\n",
    "  - The first run pins the commit in .rv-pull.json, so a branch that moves between runs\n",
    "    cannot mix revisions; a --revision that is another commit, into the same folder, is\n",
    "    refused (exit 2), and so is a catalog pin that names another commit than the folder's.\n",
    "    To move a folder to a newer commit, remove it and pull again.\n",
    "  - Ctrl-C, SIGTERM and SIGHUP stop cleanly (exit 7) and print the rerun line naming your\n",
    "    command. A second Ctrl-C exits at once (still resumable). If the download is killed\n",
    "    (out of memory, kill -9), rv says so and prints the same rerun line.\n",
    "  - Connection drops and stalls (no data for 30 s) are retried with backoff (1, 2, 4, 8,\n",
    "    16 s). HTTP 429 waits the server's Retry-After (10 s without one); a 5xx waits its\n",
    "    Retry-After when it sends one, else the backoff; no wait is longer than 60 s. 5 retries\n",
    "    per file; the count resets whenever a retry made progress. (The file-list requests\n",
    "    retry 429 and 5xx with the backoff only.)\n",
    "  - Free space is checked before the start: download size + 256 MiB.\n",
    "  - A damaged or missing manifest in a folder rv pull made is not a dead end: every file\n",
    "    on disk is re-checked and .part files resume. That re-pins the folder to the revision's\n",
    "    current commit; files that only the old commit had may remain.\n",
    "\n",
    "VERIFICATION\n",
    "  Every file is checked before it is renamed into place: large files (Git LFS) against\n",
    "  Hugging Face's sha256, small files against their git checksum, size only when the Hub\n",
    "  lists neither. A mismatch deletes the bad copy (exit 5; a rerun downloads it again).\n",
    "  Nothing is written through a symbolic link inside the model folder: a linked directory on\n",
    "  a listed file's path is refused (exit 2, naming the link); a link at a .part or final file\n",
    "  name is removed (only the link, never its target) and replaced by a real file. The model\n",
    "  folder itself may be a link. If a link replaces a directory while a file in it downloads,\n",
    "  the finished file stays as a .part in the real directory: put that directory back and\n",
    "  the same command resumes.\n",
    "\n",
    "TAKING OVER A FOLDER\n",
    "  A <models_dir>/<folder> that exists, is not empty and was not made by rv pull is filled\n",
    "  only with your consent. rv pull first fetches the file list and checks every listed file\n",
    "  already there (it hashes each one of the right size: a large folder can take a\n",
    "  minute), then asks once on the terminal:\n",
    "    <folder> exists and was not made by rv-pull: N match Hugging Face, M will be replaced,\n",
    "    K to download — take over? Files that match Hugging Face are kept, others are replaced. [y/N]\n",
    "  --force answers yes without asking and prints the same counts; --yes does not imply\n",
    "  --force. Without a terminal and without --force the pull is refused (exit 2). Ctrl-C at\n",
    "  the question is a no (exit 2). Taking over keeps the matching files, replaces mismatched\n",
    "  or missing ones (a mismatched copy stays until its verified replacement is renamed over\n",
    "  it), and never deletes a file the list does not name (one note line lists them). Refused\n",
    "  even with --force (exit 2):\n",
    "  - no listed file matches: the folder holds something else;\n",
    "  - a <file>.part is already there: it is not rv pull's, so it is never resumed or deleted;\n",
    "  - the folder holds a pull of another repo, or of another commit.\n",
    "\n",
    "YOUR CATALOG\n",
    "  Your own entries go in a file named rv-pull-catalog.json next to the server config rv\n",
    "  uses (see WHERE FILES GO); rv pull --list, the name lookup and the download all read it.\n",
    "  The format is the built-in catalog's. One minimal entry:\n",
    "    {\"version\": 1, \"models\": [\n",
    "      {\"id\": \"qwen3-1.7b-int8\", \"repo\": \"OpenVINO/Qwen3-1.7B-int8-ov\", ",
    "\"kind\": \"text_gen\",\n",
    "       \"size_gb\": 2, \"licence\": \"apache-2.0\"}\n",
    "    ]}\n",
    "  Required: id, repo, kind, size_gb, licence. Optional: folder (default: the repo's name),\n",
    "  revision (a full 40-hex commit sha: the commit pulled, unless --revision overrides it; no\n",
    "  revision: main), about. Any other key is ignored, with one warning line naming it (so a\n",
    "  catalog written for a newer rv pull still loads). id: letters, digits, - _ .; size_gb:\n",
    "  the approximate download size in GB, >= 0 (shown by --list); kind: informational (the\n",
    "  server detects it).\n",
    "  rv pull --list --json prints the whole catalog in this format: a ready template.\n",
    "  - An entry whose id is also a built-in id replaces it (one note line names the ids it\n",
    "    replaced); the others are added. rv pull --list marks your entries [user].\n",
    "  - NAME given as org/repo: when a built-in entry and yours point at that repo, yours wins.\n",
    "  - A file that is not valid (bad JSON, a version other than 1, duplicate id, bad repo or\n",
    "    folder name, a revision that is not a full commit sha) stops rv pull (exit 2, naming the\n",
    "    file and the problem). No such file: not used.\n",
    "\n",
    "ENVIRONMENT\n",
    "  RUSTEDVINO_CONFIG   the server config rv uses: models_dir, the port, the keys file, and\n",
    "                      where rv-pull-catalog.json is looked for\n",
    "  RV_PORT             the server port for the `rv add` step (beats the config's \"port\")\n",
    "  RV_ADMIN_KEY        the admin key for the `rv add` step (beats the keys file)\n",
    "  PATH                where the helper is looked for, after the directory rv is in\n",
    "  ALL_PROXY, HTTPS_PROXY, HTTP_PROXY (or lower case)\n",
    "                      an http:// or https:// proxy for every request; the first of the\n",
    "                      three that is set and valid is used, whatever the URL's scheme.\n",
    "                      Socks proxies are not supported: a socks:// value in the first\n",
    "                      variable that is set is not used, and it hides the later ones.\n",
    "  NO_PROXY            hosts that bypass the proxy (or no_proxy): host, .host, *.host, *\n",
    "  HF_ENDPOINT         the Hub's base URL (default: https://huggingface.co), e.g. a mirror\n",
    "  RV_PULL_STALL_SECS, RV_PULL_RETRIES, RV_PULL_BACKOFF_MS, RV_PULL_POLL_MS\n",
    "                      test and slow-link tunables of the helper (see BETA)\n",
    "  RV_PULL_RERUN       internal: rv pull sets it for the helper; do not set it yourself\n",
    "  No token is used: private and gated repos are refused (exit 3).\n",
    "\n",
    "EXIT CODES\n",
    "    0  ok              every file present and verified\n",
    "    2  usage           bad arguments, or a destination the download will not write into\n",
    "    3  not-found       unknown name; repo missing, private or gated; bad revision (or the\n",
    "                       Hub answers a commit with another one); a pinned commit the Hub no\n",
    "                       longer has\n",
    "    4  network         network trouble outlasted the retries; downloaded bytes are kept\n",
    "    5  verify          a file did not match its sha256 / size; the bad copy was deleted\n",
    "    6  disk            local disk trouble: not enough free space (before the start or\n",
    "                       while writing), or a write/read the OS refused (permissions,\n",
    "                       read-only disk)\n",
    "    7  interrupted     Ctrl-C / SIGTERM / SIGHUP; a second Ctrl-C exits at once\n",
    "  127  helper-missing  the rv-pull helper is not next to rv or on PATH, or could not start\n",
    "  Rerunning the same command resumes after 4, 5 (that file starts over), 6 (once space is\n",
    "  freed; other disk errors need their cause fixed first) and 7.\n",
    "\n",
    "  rv pull itself can also end with: 128+n when the download was killed by signal n (a\n",
    "  rerun resumes); 2 when it cannot start the download (no models_dir, an unusable RV_PORT,\n",
    "  a bad answer from the helper); 1 when waiting for the helper failed; and, after a\n",
    "  complete download, the code of the `rv add` step (1 or 2 when registering failed). The\n",
    "  files stay; a rerun finds them complete and only offers `rv add` again.\n",
    "\n",
    "BETA\n",
    "  Beta: rv pull runs the rv-pull helper, a separate beta binary that ships next to rv in\n",
    "  the Linux release bundle. rv looks for it next to itself first, then on PATH; without\n",
    "  it, rv pull says so in one line and exits 127. The helper also works on its own and has\n",
    "  its own help, with the test tunables: rv-pull --help.\n",
    "\n",
    "EXAMPLES\n",
    "  # the curated catalog (plus your own entries); then as JSON, a template for your own\n",
    "  rv pull --list\n",
    "  rv pull --list --json\n",
    "  # a catalog id into <models_dir>/qwen3-0.6b-int4-ov; then it offers to register it\n",
    "  rv pull qwen3-0.6b\n",
    "  # interrupted (Ctrl-C, a dropped link)? run the very same line again: it resumes\n",
    "  rv pull qwen3-0.6b\n",
    "  # by org/repo: any public repo works (this one is the catalog's qwen3-0.6b)\n",
    "  rv pull OpenVINO/Qwen3-0.6B-int4-ov\n",
    "  # override the catalog's pinned commit (a note says when the commit you get differs)\n",
    "  rv pull qwen3-0.6b --revision main\n",
    "  # download only, and print the `rv add` line\n",
    "  rv pull qwen3-0.6b --no-add\n",
    "  # register and load it without the question (a takeover still asks: see --force)\n",
    "  rv pull qwen3-0.6b --yes\n",
    "  # take over a folder you filled yourself, without the question\n",
    "  rv pull qwen3-0.6b --force\n",
    "  # an id from your own rv-pull-catalog.json (the entry above)\n",
    "  rv pull qwen3-1.7b-int8",
);

/// Below the options in `rv pull -h`.
pub const AFTER_HELP: &str = "Resume: rerun the same command. Exit codes 0, 2-7, 127. \
                              Sections and examples: rv pull --help";

/// The arguments' texts: `(short, long)`.
pub mod arg {
    /// NAME.
    pub const NAME: (&str, &str) = (
        "a catalog id (see --list) or a Hugging Face org/repo",
        concat!(
            "a catalog id (see --list), e.g. qwen3-0.6b, or any public Hugging Face org/repo,\n",
            "e.g. OpenVINO/Qwen3-0.6B-int4-ov. Needed unless --list.",
        ),
    );
    /// `--list`.
    pub const LIST: (&str, &str) = (
        "print the catalog and exit",
        concat!(
            "print the catalog (the built-in one plus your entries, marked [user]) as a table, or\n",
            "as JSON with --json, and exit; downloads nothing. Not with NAME, --revision, --yes,\n",
            "--no-add or --force.",
        ),
    );
    /// `--revision`.
    pub const REVISION: (&str, &str) = (
        "branch, tag or commit (default: the catalog's pin, else main)",
        concat!(
            "the branch, tag or commit to pull (default: the commit the catalog entry pins, shown\n",
            "by --list; else main). It overrides the pin; a note says so when that gives another\n",
            "commit than the curated one. The first run pins the commit it resolved to; rerunning\n",
            "the same command keeps it, and a --revision (or a catalog pin) that is another commit\n",
            "is refused (exit 2).",
        ),
    );
    /// `--yes`.
    pub const YES: (&str, &str) = (
        "register and load it after the download without asking",
        concat!(
            "after the download, register and load the model without asking (default: ask on a\n",
            "terminal, print the `rv add` line without one). Does not imply --force: taking over\n",
            "a folder rv pull did not make still needs your yes or --force. Not with --no-add.",
        ),
    );
    /// `--no-add`.
    pub const NO_ADD: (&str, &str) = (
        "download only; print the `rv add` line",
        concat!(
            "download only: print the `rv add` line instead of offering it (default: offer it).\n",
            "Not with --yes.",
        ),
    );
    /// `--force`.
    pub const FORCE: (&str, &str) = (
        "take over a folder rv pull did not make, without asking",
        concat!(
            "take over a model folder rv pull did not make without asking (default: ask on a\n",
            "terminal, refuse without one): matching files are kept, others are replaced,\n",
            "nothing is deleted. --yes does not imply it. It does not override the refusals\n",
            "listed under TAKING OVER A FOLDER.",
        ),
    );
    /// `--json` (shared by every verb; this is what it does on `rv pull`).
    pub const JSON: (&str, &str) = (
        "with --list: the catalog as JSON; otherwise no effect",
        concat!(
            "with --list: print the catalog as JSON, in the catalog file format (no [user] marks),\n",
            "a template for rv-pull-catalog.json. Otherwise it has no effect on rv pull beyond\n",
            "dropping the blank lines rv prints around the output. Default: off.",
        ),
    );
    /// `--admin-key`.
    pub const ADMIN_KEY: (&str, &str) = (
        "the admin key for the `rv add` step",
        concat!(
            "the admin key for the `rv add` step after the download (default: $RV_ADMIN_KEY,\n",
            "else the first admin key in the config's keys file). The download needs none.",
        ),
    );
    /// `--port`.
    pub const PORT: (&str, &str) = (
        "the server port for the `rv add` step",
        concat!(
            "the server port for the `rv add` step after the download (default: $RV_PORT, else\n",
            "the config's \"port\", else 11437). The download does not use the server.",
        ),
    );
}
