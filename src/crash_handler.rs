//! Last-resort logging for native (non-Rust) crashes.
//!
//! `OpenVINO`'s C++ runtime can segfault inside a model's dedicated OS thread
//! (2026-07-06 — `internvl2.5-8b-int4-ov` VLM SIGSEGV, see
//! the project's internal engineering log). Rust's panic machinery never runs for these: the whole process
//! just vanishes, leaving a bare `segfault at ...` line in `dmesg` and
//! nothing at all in the application log. This installs a handler for the
//! fatal signals that writes a marker plus a raw backtrace to stderr —
//! captured by every launch script's `... > "$LOG_FILE" 2>&1` redirect —
//! before letting the signal finish the crash normally (core dump included),
//! so a crash is diagnosable from the log alone.
//!
//! # Linux: fault diagnostics (0.9.2, W6a)
//!
//! On Linux the handler is an `SA_SIGINFO` handler and, before the backtrace,
//! also writes:
//! - `si_code` (named for SIGSEGV / SIGBUS / SIGILL and the generic "sent"
//!   codes) and `si_addr` — the latter only when the signal is a real fault
//!   (`si_code > 0`, not `SI_KERNEL`); for a sent signal (e.g. `abort()` →
//!   `SI_TKILL`) the union holds a pid/uid, not an address;
//! - the faulting thread's TID and name (engine threads are named, e.g.
//!   `cb-engine`, `stt-engine-…`, truncated by the kernel to 15 bytes);
//! - on `x86_64`, from the `ucontext`: RIP, RSP, the trap number and page-fault
//!   error code, decoded as instruction fetch / data read / data write and
//!   not-present / protection violation — the line that tells a jump into
//!   freed JIT code (`instruction fetch, page not present`, `si_addr == RIP`)
//!   from live code faulting on freed data;
//! - the `/proc/self/maps` lines covering RIP, RSP and `si_addr` (or
//!   `no mapping`), each with the address's offset into the mapping and its
//!   **file offset** in the mapped file. A file offset is not what
//!   `addr2line -e <file>` takes (it wants an ELF virtual address): convert
//!   with `vaddr = file_offset - p_offset + p_vaddr` of the `LOAD` segment
//!   from `readelf -lW <file>`, or use the backtrace's `(+0x…)` value for the
//!   same frame, which glibc already prints as a link-time address;
//! - the word at RSP, read with `process_vm_readv` on our own pid (an
//!   unreadable address — e.g. a stack overflow into a guard page, which
//!   recent glibc makes invisible in maps — is an `EFAULT` return, printed as
//!   `*(rsp) not read (...)`, never a second fault), and its own maps line.
//!   For an instruction-fetch
//!   fault right after a `call` into a bad target it is the caller's return
//!   address (the line says so); otherwise it is labelled `top of stack`;
//! - the backtrace — skipped (`backtrace skipped: PC not in a readable
//!   mapping`) when RIP is not in a readable mapping, because glibc's unwinder
//!   reads at the PC and faults there, killing the process mid-report
//!   (owner decision 2026-11-27). If /proc/self/maps could not be read the
//!   mapping is unknown: `PC mapping unknown (maps unreadable)`, and the
//!   backtrace is attempted;
//! - `=== RustedVINO: end of crash report ===` — absent when the report died
//!   before it (a nested fault, or a hang in the backtrace, see below).
//!
//! A per-thread alternate signal stack ([`prepare_engine_thread`]) is set up
//! at the start of every engine thread and every tokio runtime / blocking-pool
//! thread (`main.rs` `on_thread_start`), so a stack
//! overflow there is still reported. Threads `OpenVINO` / TBB create
//! internally have no altstack: a fault there is reported on the thread's own
//! (large) stack, except when the fault *is* a stack overflow. Other std
//! threads (`vram-probe`, `shutdown-sigwait`, `rv-evict-join`, the stall/FFI
//! watchers, ...) keep std's own ~8 KiB altstack, which the kernel's signal
//! frame shares. To leave room there the handler's buffers live in a static
//! (`linux::SCRATCH`, claimed with an atomic flag), not on the stack. The
//! kernel frame size is CPU-dependent: `getauxval(AT_MINSIGSTKSZ)` is 3632 B
//! on Lunar Lake (its xsave area includes PKU state). AMX tile data (Xeon
//! Sapphire Rapids and later) adds 8 KiB to the frame once the process has
//! enabled AMX (oneDNN can), more than std's whole altstack, so there a
//! fault on such a thread is reported only partly or not at all. Not
//! measured on such a CPU. A std thread that runs `OpenVINO` code should
//! call [`prepare_engine_thread`].
//!
//! # What the handler calls (async-signal-safety)
//!
//! The handler never allocates, formats with `format!`, logs through
//! `tracing`, or panics: all buffer access is bounds-checked with `get`, and
//! the remaining plain integer arithmetic (`+= 1` on bounded counters, shifts
//! by fewer than 64, offsets inside fixed buffers) is bounded by the buffer
//! sizes, so it cannot overflow. It takes no lock of its own: the static
//! scratch buffers are claimed with one lock-free atomic swap, and a second
//! fatal signal arriving while they are claimed skips the details (it never
//! waits). The external calls it makes:
//!
//! - **POSIX async-signal-safe** (POSIX.1-2017 XSH §2.4.3 "Signal Actions",
//!   the list reproduced in Linux `signal-safety(7)`): `write`, `open`,
//!   `read`, `close`.
//! - **Linux syscalls, not in the POSIX list** (POSIX does not cover them):
//!   `syscall(SYS_gettid)`, `prctl(PR_GET_NAME)` and `process_vm_readv`. All
//!   are thin glibc wrappers that execute one system call — no userspace
//!   lock, buffer or allocation; they only touch `errno` (read back through
//!   `__errno_location`, a thread-local slot). `process_vm_readv` reports an
//!   unreadable source as `EFAULT`; it never raises a signal. `getpid` (for
//!   its pid argument) is in the POSIX list.
//! - **glibc, not in the POSIX list and not fully async-signal-safe:**
//!   `backtrace` and `backtrace_symbols_fd` (the pre-existing backtrace
//!   output). [`install`] makes `backtrace`'s first call at startup, so its
//!   lazy `dlopen` of `libgcc_s` (malloc + locks) never happens in the
//!   handler. What remains: the unwinder finds each frame's unwind data
//!   through `dl_iterate_phdr` / `_dl_find_object`, and
//!   `backtrace_symbols_fd` resolves symbols with `_dl_addr`; both can take
//!   the dynamic loader's lock. A crash while another thread holds it (a
//!   concurrent `dlopen` / `dlclose`, e.g. a plugin load) can hang the
//!   handler with a partial report and no end line. `backtrace_symbols_fd`
//!   does avoid `malloc`, unlike `backtrace_symbols`. Both run last, so
//!   everything above is already written if they misbehave; the worst case
//!   observed, a PC in unmapped memory, skips them.
//! - **Atomics:** one `AtomicBool` swap / store (lock-free on x86-64).
//! - Plain memory reads: only the kernel-provided `siginfo_t` / `ucontext_t`
//!   (the word at RSP goes through `process_vm_readv`).
//! - A second fatal signal while another thread's report holds the static
//!   scratch skips the details but still attempts the backtrace: frames in
//!   the common case, at the risk of dying in the unwinder on an unmapped PC.
//!
//! The non-Linux Unix handler is the original one (signal name + backtrace).

use std::os::raw::c_int;

/// Signals that mean the process is already corrupted. Logged, then the
/// default disposition finishes the job — no attempt to continue running;
/// resuming a thread after SIGSEGV/SIGBUS/SIGILL is undefined behaviour.
const FATAL_SIGNALS: [c_int; 4] = [libc::SIGSEGV, libc::SIGABRT, libc::SIGBUS, libc::SIGILL];

/// Bytes reserved for the alternate signal stack the handler runs on. A
/// SIGSEGV from stack overflow means the normal stack is exhausted; without
/// an altstack the handler itself would fault on entry and nothing would be
/// logged. Sized well above the kernel's signal frame, the handler's
/// fixed-size locals (a 64-slot pointer array; its other buffers are in a
/// static on Linux) and the unwinder's own frames. Deliberately not `libc::SIGSTKSZ` — recent
/// glibc made that a runtime (non-const) value the compiler can't use as an
/// array length.
const ALT_STACK_SIZE: usize = 64 * 1024;

/// Max stack frames captured for the crash backtrace — a generous fixed
/// bound so the handler never needs to allocate.
const MAX_FRAMES: usize = 64;

/// Installs the crash handler. Call once at startup, before any `OpenVINO`
/// engine thread spawns, so a crash on any of them is caught.
///
/// # Safety rationale
///
/// `sigaltstack`/`sigaction` are raw FFI: the compiler can't verify the
/// handler's signature matches what the kernel will call, or that installing
/// it can't race a signal. Soundness relies on:
///
/// 1. The handler only calls the functions listed in the module doc ("What
///    the handler calls") and never allocates, locks, or panics.
/// 2. The one-time `libc::backtrace` warmup call below runs the unwinder's
///    lazy `dlopen("libgcc_s.so.1")` here, outside signal context. glibc does
///    that dlopen — which mallocs and takes locks — on a backtrace's *first*
///    call ever, from any thread. Without this warmup, a crash on a thread
///    that happened to be holding the malloc lock would deadlock inside the
///    handler instead of logging anything.
/// 3. `SA_RESETHAND` resets the disposition to `SIG_DFL` before the handler
///    runs, so the handler returning normally lets the same fault re-execute
///    under the default disposition — producing the normal core-dump /
///    process-death behaviour instead of us reimplementing it, and guarding
///    against a fault inside the handler itself recursing forever.
/// 4. On Linux the handler is registered with `SA_SIGINFO`, so the kernel
///    calls it with the three-argument signature
///    `(c_int, *mut siginfo_t, *mut c_void)` it is declared with.
pub fn install() {
    // Force the unwinder's one-time dlopen now, at a safe point — see safety
    // rationale point 2. The result is discarded; only the side effect
    // (unwinder loaded and ready) matters.
    let mut warmup: [*mut libc::c_void; 1] = [std::ptr::null_mut()];
    // SAFETY: `warmup` is a valid, writable array of 1 pointer slot and we
    // pass its length 1, so `backtrace` writes at most one element in bounds.
    unsafe {
        libc::backtrace(warmup.as_mut_ptr(), 1);
    }

    // SAFETY: `ALT_STACK` is a process-lifetime static only ever handed to the
    // kernel here (no Rust reference to it is created — `addr_of_mut!`), so
    // the kernel may write to it at any time without aliasing Rust data;
    // `install` runs once at startup. `action` is fully initialised (zeroed,
    // then the fields set); the handler pointer matches the flags (point 4).
    unsafe {
        static mut ALT_STACK: [u8; ALT_STACK_SIZE] = [0; ALT_STACK_SIZE];
        let stack = libc::stack_t {
            ss_sp: std::ptr::addr_of_mut!(ALT_STACK).cast(),
            ss_flags: 0,
            ss_size: ALT_STACK_SIZE,
        };
        if libc::sigaltstack(&raw const stack, std::ptr::null_mut()) != 0 {
            tracing::warn!("sigaltstack failed — crash handler skips the stack-overflow case");
        }

        let mut action: libc::sigaction = std::mem::zeroed();
        #[cfg(target_os = "linux")]
        {
            action.sa_sigaction = linux::handle_fatal_signal_info as *const () as usize;
            action.sa_flags = libc::SA_ONSTACK | libc::SA_RESETHAND | libc::SA_SIGINFO;
        }
        #[cfg(not(target_os = "linux"))]
        {
            action.sa_sigaction = handle_fatal_signal as *const () as usize;
            action.sa_flags = libc::SA_ONSTACK | libc::SA_RESETHAND;
        }
        libc::sigemptyset(&raw mut action.sa_mask);
        for &sig in &FATAL_SIGNALS {
            if libc::sigaction(sig, &raw const action, std::ptr::null_mut()) != 0 {
                tracing::warn!(signal = sig, "failed to install crash handler for signal");
            }
        }
    }
}

/// Signal-safe crash handler: writes the signal name and a raw backtrace to
/// stderr, then returns so the reset-to-default disposition (`SA_RESETHAND`)
/// finishes the crash normally. Must not allocate, lock, or panic — see
/// [`install`]'s safety rationale.
#[cfg(not(target_os = "linux"))]
extern "C" fn handle_fatal_signal(sig: c_int) {
    const HEADER: &[u8] = b"\n=== RustedVINO: fatal signal received ===\n";
    // SAFETY: `write` gets pointers to 'static byte strings with their exact
    // lengths; it is async-signal-safe (POSIX).
    unsafe {
        libc::write(libc::STDERR_FILENO, HEADER.as_ptr().cast(), HEADER.len());
        let name = signal_name(sig);
        libc::write(libc::STDERR_FILENO, name.as_ptr().cast(), name.len());
    }
    write_backtrace();
}

/// Writes the raw backtrace of the current thread to stderr (signal context).
fn write_backtrace() {
    let mut frames: [*mut libc::c_void; MAX_FRAMES] = [std::ptr::null_mut(); MAX_FRAMES];
    // SAFETY: `frames` is a valid writable array of MAX_FRAMES slots and we
    // pass that length, so `backtrace` stays in bounds; `backtrace_symbols_fd`
    // reads only the `count` (<= MAX_FRAMES) entries `backtrace` filled.
    // Signal-safety of the two calls: see the module doc (warm-up in install).
    unsafe {
        // MAX_FRAMES is a small fixed compile-time constant, always in c_int
        // range — no truncation or sign-wrap is actually possible here.
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let count = libc::backtrace(frames.as_mut_ptr(), MAX_FRAMES as c_int);
        libc::backtrace_symbols_fd(frames.as_ptr(), count, libc::STDERR_FILENO);
    }
}

/// Human-readable name for the signals in [`FATAL_SIGNALS`], newline-
/// terminated for a direct `write(2)`.
fn signal_name(sig: c_int) -> &'static str {
    match sig {
        libc::SIGSEGV => "signal 11 (SIGSEGV — segmentation fault)\n",
        libc::SIGABRT => "signal 6 (SIGABRT — abort)\n",
        libc::SIGBUS => "signal 7 (SIGBUS — bus error)\n",
        libc::SIGILL => "signal 4 (SIGILL — illegal instruction)\n",
        _ => "signal (unrecognised)\n",
    }
}

#[cfg(target_os = "linux")]
pub use linux::prepare_engine_thread;

#[cfg(target_os = "linux")]
mod linux {
    use super::{ALT_STACK_SIZE, signal_name, write_backtrace};
    use std::cell::OnceCell;
    use std::os::raw::{c_int, c_void};

    // si_code values, kernel UAPI `asm-generic/siginfo.h` (not all exported
    // by the `libc` crate).
    const SEGV_MAPERR: c_int = 1;
    const SEGV_ACCERR: c_int = 2;
    const SEGV_BNDERR: c_int = 3;
    const SEGV_PKUERR: c_int = 4;
    const BUS_ADRALN: c_int = 1;
    const BUS_ADRERR: c_int = 2;
    const BUS_OBJERR: c_int = 3;
    const BUS_MCEERR_AR: c_int = 4;
    const BUS_MCEERR_AO: c_int = 5;
    const SI_USER: c_int = 0;
    const SI_KERNEL: c_int = 0x80;
    const SI_QUEUE: c_int = -1;
    const SI_TIMER: c_int = -2;
    const SI_TKILL: c_int = -6;

    /// Capacity of one formatted output line.
    const LINE_CAP: usize = 256;
    /// Bytes of a maps line kept before deciding whether it matches — enough
    /// for `start-end perms offset ` (16+1+16+1+4+1+16+1 = 56 at most).
    const HEAD_CAP: usize = 80;
    /// Addresses looked up in one maps pass.
    pub(super) const MAX_TARGETS: usize = 3;
    /// Read chunk for `/proc/self/maps` (in [`SCRATCH`], not on the stack);
    /// lines spanning chunks are handled.
    const READ_CHUNK: usize = 1024;

    /// The Linux `SA_SIGINFO` crash handler. See the module doc for what it
    /// writes and which calls it makes; it returns so `SA_RESETHAND`'s default
    /// disposition finishes the crash (re-raise on return).
    pub(super) extern "C" fn handle_fatal_signal_info(
        sig: c_int,
        info: *mut libc::siginfo_t,
        ctx: *mut c_void,
    ) {
        write_all(b"\n=== RustedVINO: fatal signal received ===\n");
        write_all(signal_name(sig).as_bytes());
        let ordering = std::sync::atomic::Ordering::AcqRel;
        let pc = if SCRATCH_CLAIMED.swap(true, ordering) {
            // Trade-off (kept on purpose): the loser knows nothing about its
            // PC, so it still attempts the backtrace — that yields frames in
            // the common case, at the risk of dying in the unwinder if its PC
            // is unmapped (the end line below is then missing).
            write_all(b"details skipped: another crash report is being written right now\n");
            PcMapping::NotDecoded
        } else {
            // SAFETY: this invocation just won the claim (swap returned
            // false), so no other `&mut` to the scratch exists — see the
            // `Sync` impl of `ScratchCell`. The reference is dropped before
            // the claim is released below.
            let scratch = unsafe { &mut *SCRATCH.0.get() };
            let r = report(sig, info, ctx, scratch);
            SCRATCH_CLAIMED.store(false, std::sync::atomic::Ordering::Release);
            r
        };
        // Observed (tests/crash_handler.rs, freed_code): with RIP in unmapped
        // memory glibc's `backtrace` faults (the unwinder reads at the PC) and
        // the process dies mid-report. So skip it then; returning re-runs the
        // fault under the default action (owner decision 2026-11-27, R5).
        match pc {
            PcMapping::Unreadable => {
                write_all(b"backtrace skipped: PC not in a readable mapping\n");
            }
            PcMapping::Unknown => {
                write_all(b"PC mapping unknown (maps unreadable)\n");
                write_all(b"backtrace:\n");
                write_backtrace();
            }
            PcMapping::Readable | PcMapping::NotDecoded => {
                write_all(b"backtrace:\n");
                write_backtrace();
            }
        }
        // Missing in a log = the report died before here (e.g. a fault in
        // the backtrace; SA_RESETHAND turns a nested fault into a silent
        // default-disposition death).
        write_all(b"=== RustedVINO: end of crash report ===\n");
    }

    /// Everything between the signal line and the backtrace. Returns what the
    /// maps pass found for RIP.
    ///
    /// Stack budget: on threads that never called [`prepare_engine_thread`]
    /// this runs on std's own per-thread altstack (`SIGSTKSZ`-class, ~8 KiB,
    /// shared with the kernel's signal frame), so its buffers are in
    /// [`SCRATCH`], and it is `inline(never)` so its frame is gone before
    /// `backtrace` runs (test:
    /// `a_fault_on_a_thread_without_the_engine_altstack_is_fully_reported`).
    #[inline(never)]
    fn report(
        sig: c_int,
        info: *mut libc::siginfo_t,
        ctx: *mut c_void,
        scratch: &mut Scratch,
    ) -> PcMapping {
        let Scratch { line: l, buf, scan } = scratch;
        // SAFETY: with SA_SIGINFO the kernel passes a pointer to a valid
        // siginfo_t that lives for the handler's duration; we only read it
        // (null-checked anyway). `si_addr()` reads the union's fault-address
        // member, which is meaningful only when `fault_address_valid` — we
        // read it unconditionally (it is plain memory) but print it only then.
        let (code, addr) = if info.is_null() {
            (None, 0)
        } else {
            unsafe { (Some((*info).si_code), (*info).si_addr() as u64) }
        };
        let addr_valid = code.is_some_and(|c| fault_address_valid(sig, c));
        let faulted = code.is_some_and(|c| c > 0);

        l.clear();
        match code {
            Some(c) => {
                l.push(b"si_code ")
                    .dec_signed(i64::from(c))
                    .push(b" (")
                    .push(si_code_name(sig, c).as_bytes())
                    .push(b")");
            }
            None => {
                l.push(b"si_code n/a (no siginfo)");
            }
        }
        if addr_valid {
            l.push(b" si_addr ").hex(addr);
        } else if code == Some(SI_KERNEL) {
            l.push(b" si_addr n/a (kernel-generated, e.g. #GP on a non-canonical address)");
        } else {
            l.push(b" si_addr n/a (signal was sent, not a fault)");
        }
        l.push(b"\n");
        write_all(l.as_bytes());

        write_thread_line(l);

        let regs = read_regs(ctx);
        if let Some(r) = regs {
            l.clear();
            l.push(b"rip ").hex(r.rip).push(b" rsp ").hex(r.rsp);
            if faulted {
                l.push(b" trapno ")
                    .dec(r.trapno)
                    .push(b" (")
                    .push(trap_name(r.trapno).as_bytes())
                    .push(b") err ")
                    .hex(r.err);
            }
            l.push(b"\n");
            write_all(l.as_bytes());
            if faulted {
                l.clear();
                l.push(b"fault: ")
                    .push(describe_fault(r.trapno, r.err, addr_valid && addr == r.rip).as_bytes())
                    .push(b"\n");
                write_all(l.as_bytes());
            }
        } else {
            write_all(b"registers: not decoded on this architecture\n");
        }

        // Maps pass 1: RIP, RSP, si_addr.
        write_all(b"maps (/proc/self/maps lines covering the addresses):\n");
        let mut targets: [(&'static [u8], u64); MAX_TARGETS] = [(b"", 0); MAX_TARGETS];
        let mut n = 0;
        if let Some(r) = regs {
            targets[0] = (b"rip", r.rip);
            targets[1] = (b"rsp", r.rsp);
            n = 2;
        }
        if addr_valid && let Some(slot) = targets.get_mut(n) {
            *slot = (b"si_addr", addr);
            n += 1;
        }
        let hits = scan_maps(scan, buf, targets.get(..n).unwrap_or(&[]));

        // The word at RSP, read with `process_vm_readv` on our own pid so an
        // unreadable address is an EFAULT return, never a nested fault. A
        // plain load cannot be guarded: a stack overflow leaves RSP in the
        // stack's guard region, which glibc 2.43 installs with
        // MADV_GUARD_INSTALL inside the `rw-p` stack mapping, invisible in
        // /proc/self/maps (observed, kernel 7.0); and maps is only a snapshot.
        if let Some(r) = regs {
            // The return-address reading only fits a fetch fault (a call into
            // a bad target); for a data fault it is just a stack word.
            let fetch =
                faulted && ((r.trapno == 14 && r.err & 0x10 != 0) || (addr_valid && addr == r.rip));
            write_rsp_word(l, scan, buf, r.rsp, fetch);
        }

        classify_pc(regs.is_some(), hits)
    }

    /// RIP's [`PcMapping`] from whether registers were decoded (then RIP is
    /// target 0 of the maps pass) and that pass's result (`None` = maps
    /// unreadable).
    pub(super) fn classify_pc(
        decoded: bool,
        hits: Option<[Option<Hit>; MAX_TARGETS]>,
    ) -> PcMapping {
        match (decoded, hits) {
            (false, _) => PcMapping::NotDecoded,
            (true, None) => PcMapping::Unknown,
            (true, Some(h)) if h.first().copied().flatten().is_some_and(|m| m.readable) => {
                PcMapping::Readable
            }
            (true, Some(_)) => PcMapping::Unreadable,
        }
    }

    /// The `*(rsp)` line (and the maps line of the word read), or why it was
    /// not read. `fetch` = the fault was an instruction fetch.
    #[inline(never)]
    fn write_rsp_word(
        l: &mut LineBuf,
        scan: &mut MapsScan,
        buf: &mut [u8; READ_CHUNK],
        rsp: u64,
        fetch: bool,
    ) {
        match read_word(rsp) {
            Ok(word) => {
                l.clear();
                l.push(b"*(rsp) ").hex(word).push(if fetch {
                    b" (the caller's return address if the fault came right after a call)\n"
                        .as_slice()
                } else {
                    b" (top of stack)\n".as_slice()
                });
                write_all(l.as_bytes());
                scan_maps(scan, buf, &[(b"*(rsp)", word)]);
            }
            Err(errno) => {
                l.clear();
                l.push(b"*(rsp) not read (process_vm_readv errno ")
                    .dec_signed(i64::from(errno))
                    .push(if errno == libc::EFAULT {
                        b": rsp not readable, e.g. a stack overflow into the guard page)\n"
                            .as_slice()
                    } else {
                        b")\n".as_slice()
                    });
                write_all(l.as_bytes());
            }
        }
    }

    /// What the maps pass said about RIP — decides whether the backtrace runs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum PcMapping {
        /// No registers decoded (other architectures, no context, or the scratch
        /// was claimed by another report): backtrace as before.
        NotDecoded,
        /// /proc/self/maps could not be read: unknown, backtrace attempted.
        Unknown,
        /// RIP is in a readable mapping.
        Readable,
        /// RIP is in no mapping or an unreadable one: the backtrace is skipped.
        Unreadable,
    }

    /// Reads the 8-byte word at `addr` of this process without touching it
    /// directly: `process_vm_readv(getpid(), …)`. Returns the errno on failure
    /// (`EFAULT` for an unmapped, guard or otherwise unreadable address;
    /// `EPERM` / `ENOSYS` where a sandbox forbids the call).
    ///
    /// Signal safety: `getpid` is in the POSIX list; `process_vm_readv` is a
    /// raw syscall wrapper (glibc: one `syscall` instruction, no lock, no
    /// allocation, only `errno`). The kernel copies through the page tables
    /// and reports a fault as `EFAULT` instead of raising a signal. Reading our
    /// own memory passes the ptrace access check (same thread group), also
    /// with `PR_SET_DUMPABLE` 0. A seccomp filter whose action for
    /// `process_vm_readv` is a kill (`SECCOMP_RET_KILL_*`) instead of an errno
    /// ends the process here, inside the crash report (w6 M1); an `EPERM` /
    /// `ENOSYS` filter is handled as above.
    fn read_word(addr: u64) -> Result<u64, c_int> {
        let mut word: u64 = 0;
        let local = libc::iovec {
            iov_base: (&raw mut word).cast(),
            iov_len: 8,
        };
        let remote = libc::iovec {
            iov_base: addr as *mut c_void,
            iov_len: 8,
        };
        // SAFETY: `local` describes the 8 writable bytes of `word`, which
        // outlives the call; `remote` is only an address the kernel reads
        // through our page tables (never dereferenced by us), so any value is
        // fine. One iovec each, flags 0.
        let n = unsafe {
            libc::process_vm_readv(libc::getpid(), &raw const local, 1, &raw const remote, 1, 0)
        };
        if n == 8 {
            Ok(word)
        } else if n < 0 {
            // SAFETY: `__errno_location` returns this thread's errno slot,
            // always valid; reading it is async-signal-safe.
            Err(unsafe { *libc::__errno_location() })
        } else {
            // A partial read (the word straddles into an unreadable page).
            Err(libc::EFAULT)
        }
    }

    /// Whether `si_addr` holds a fault address for this signal / code: the
    /// fault codes (> 0) of SIGSEGV / SIGBUS / SIGILL, except `SI_KERNEL`
    /// (kernel-generated, address 0). Sent signals (`<= 0`) carry pid/uid.
    pub(super) fn fault_address_valid(sig: c_int, code: c_int) -> bool {
        matches!(sig, libc::SIGSEGV | libc::SIGBUS | libc::SIGILL) && code > 0 && code != SI_KERNEL
    }

    /// Name and meaning of `si_code` for `sig`.
    pub(super) fn si_code_name(sig: c_int, code: c_int) -> &'static str {
        match (sig, code) {
            (_, SI_USER) => "SI_USER — sent by kill()",
            (_, SI_KERNEL) => "SI_KERNEL — sent by the kernel",
            (_, SI_QUEUE) => "SI_QUEUE — sent by sigqueue()",
            (_, SI_TIMER) => "SI_TIMER — POSIX timer",
            (_, SI_TKILL) => "SI_TKILL — sent by tkill()/raise()/abort()",
            (libc::SIGSEGV, SEGV_MAPERR) => "SEGV_MAPERR — address not mapped",
            (libc::SIGSEGV, SEGV_ACCERR) => "SEGV_ACCERR — invalid permissions for mapped object",
            (libc::SIGSEGV, SEGV_BNDERR) => "SEGV_BNDERR — failed address bound check",
            (libc::SIGSEGV, SEGV_PKUERR) => "SEGV_PKUERR — protection key check",
            (libc::SIGBUS, BUS_ADRALN) => "BUS_ADRALN — invalid address alignment",
            (libc::SIGBUS, BUS_ADRERR) => "BUS_ADRERR — nonexistent physical address",
            (libc::SIGBUS, BUS_OBJERR) => "BUS_OBJERR — object-specific hardware error",
            (libc::SIGBUS, BUS_MCEERR_AR) => "BUS_MCEERR_AR — machine check, action required",
            (libc::SIGBUS, BUS_MCEERR_AO) => "BUS_MCEERR_AO — machine check, action optional",
            (libc::SIGILL, 1) => "ILL_ILLOPC — illegal opcode",
            (libc::SIGILL, 2) => "ILL_ILLOPN — illegal operand",
            (libc::SIGILL, 3) => "ILL_ILLADR — illegal addressing mode",
            (libc::SIGILL, 4) => "ILL_ILLTRP — illegal trap",
            (libc::SIGILL, 5) => "ILL_PRVOPC — privileged opcode",
            (libc::SIGILL, 6) => "ILL_PRVREG — privileged register",
            (libc::SIGILL, 7) => "ILL_COPROC — coprocessor error",
            (libc::SIGILL, 8) => "ILL_BADSTK — internal stack error",
            _ => "unrecognised",
        }
    }

    /// x86 exception vector names for the trap numbers a fatal signal can
    /// come from.
    pub(super) fn trap_name(trapno: u64) -> &'static str {
        match trapno {
            0 => "#DE divide error",
            3 => "#BP breakpoint",
            6 => "#UD invalid opcode",
            12 => "#SS stack-segment fault",
            13 => "#GP general protection, e.g. a non-canonical address",
            14 => "#PF page fault",
            17 => "#AC alignment check",
            _ => "other",
        }
    }

    /// Decodes an x86 page-fault error code (bit 0 P: protection violation
    /// vs not present; bit 1 W: write; bit 4 I: instruction fetch).
    /// `pc_is_addr` = `si_addr == RIP`, an instruction fetch even if the I bit
    /// is absent.
    pub(super) fn describe_fault(trapno: u64, err: u64, pc_is_addr: bool) -> &'static str {
        if trapno != 14 {
            return if pc_is_addr {
                "not a page fault; fault address == RIP (instruction fetch)"
            } else {
                "not a page fault (see trapno)"
            };
        }
        let present = err & 0x1 != 0;
        let write = err & 0x2 != 0;
        let fetch = err & 0x10 != 0 || pc_is_addr;
        match (fetch, write, present) {
            (true, _, false) => {
                "instruction fetch, page not present (PC in unmapped memory, e.g. freed JIT code)"
            }
            (true, _, true) => {
                "instruction fetch, protection violation (PC in non-executable memory)"
            }
            (false, true, false) => "data write, page not present (unmapped address)",
            (false, true, true) => "data write, protection violation (read-only memory)",
            (false, false, false) => "data read, page not present (unmapped address)",
            (false, false, true) => "data read, protection violation (unreadable memory)",
        }
    }

    /// RIP / RSP / trap number / error code from the signal's `ucontext`.
    #[derive(Clone, Copy)]
    struct Regs {
        rip: u64,
        rsp: u64,
        trapno: u64,
        err: u64,
    }

    #[cfg(target_arch = "x86_64")]
    fn read_regs(ctx: *mut c_void) -> Option<Regs> {
        if ctx.is_null() {
            return None;
        }
        // SAFETY: with SA_SIGINFO the third argument is a pointer to the
        // kernel-written `ucontext_t` of the interrupted thread, valid for the
        // handler's duration; we only read its general-register array, whose
        // layout `libc` mirrors from glibc's x86_64 `<sys/ucontext.h>`.
        let g = unsafe { &(*ctx.cast::<libc::ucontext_t>()).uc_mcontext.gregs };
        let reg = |idx: c_int| {
            usize::try_from(idx)
                .ok()
                .and_then(|i| g.get(i))
                .map_or(0, |v| v.cast_unsigned())
        };
        Some(Regs {
            rip: reg(libc::REG_RIP),
            rsp: reg(libc::REG_RSP),
            trapno: reg(libc::REG_TRAPNO),
            err: reg(libc::REG_ERR),
        })
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn read_regs(_ctx: *mut c_void) -> Option<Regs> {
        None
    }

    /// `thread tid N name "…"` for the current (faulting) thread.
    #[inline(never)]
    fn write_thread_line(l: &mut LineBuf) {
        // SAFETY: `syscall(SYS_gettid)` takes no pointer arguments and only
        // returns the caller's TID (a raw syscall, see the module doc).
        let tid = unsafe { libc::syscall(libc::SYS_gettid) };
        let mut name = [0u8; 16];
        // SAFETY: PR_GET_NAME writes at most 16 bytes (TASK_COMM_LEN,
        // NUL-terminated) to the pointer; `name` is a 16-byte writable buffer.
        let rc = unsafe { libc::prctl(libc::PR_GET_NAME, name.as_mut_ptr()) };
        l.clear();
        l.push(b"thread tid ").dec_signed(tid).push(b" name \"");
        if rc == 0 {
            let len = name.iter().position(|&b| b == 0).unwrap_or(name.len());
            l.push(name.get(..len).unwrap_or(&[]));
        } else {
            l.push(b"?");
        }
        l.push(b"\"\n");
        write_all(l.as_bytes());
    }

    /// Writes `bytes` to stderr, retrying short writes; gives up on error.
    fn write_all(mut bytes: &[u8]) {
        while !bytes.is_empty() {
            // SAFETY: pointer and length come from a valid slice; `write` is
            // async-signal-safe (POSIX).
            let n = unsafe { libc::write(libc::STDERR_FILENO, bytes.as_ptr().cast(), bytes.len()) };
            let Ok(n) = usize::try_from(n) else { return };
            if n == 0 {
                return;
            }
            bytes = bytes.get(n..).unwrap_or(&[]);
        }
    }

    /// One `/proc/self/maps` pass for `targets`: matching lines are written to
    /// stderr as they stream past, then a `no mapping` line per target nothing
    /// covered. Returns the mapping each target fell in, or `None` when the
    /// maps could not be read in full (open failed, a read failed — also after
    /// earlier chunks — or the first read returned nothing) — then nothing is
    /// known about any target.
    ///
    /// Not atomic: a matched line goes out in several `write(2)` calls, so a
    /// line another thread logs at the same moment can land inside it; and the
    /// maps can change between this pass and the next (`*(rsp)`) — each pass
    /// is a snapshot of its own moment.
    #[inline(never)]
    fn scan_maps(
        scan: &mut MapsScan,
        buf: &mut [u8; READ_CHUNK],
        targets: &[(&'static [u8], u64)],
    ) -> Option<[Option<Hit>; MAX_TARGETS]> {
        let mut sink = |b: &[u8]| write_all(b);
        scan.start(targets);
        // SAFETY: the path is a NUL-terminated 'static C string; `open` is
        // async-signal-safe (POSIX).
        let fd = unsafe {
            libc::open(
                c"/proc/self/maps".as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            write_all(b"  /proc/self/maps: open failed\n");
            return None;
        }
        let mut got_any = false;
        // w6 M2: a read error part-way leaves the scan incomplete (a target's line may be
        // unread), so it is reported like an unreadable file, not as "no mapping".
        let mut read_failed = false;
        loop {
            // SAFETY: `buf` is a valid writable buffer of `buf.len()` bytes;
            // `read` is async-signal-safe (POSIX).
            let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
            let Ok(n) = usize::try_from(n) else {
                read_failed = true;
                break;
            };
            if n == 0 {
                break;
            }
            got_any = true;
            scan.feed(buf.get(..n).unwrap_or(&[]), &mut sink);
        }
        // SAFETY: `fd` is the descriptor opened above, closed once; `close`
        // is async-signal-safe (POSIX).
        unsafe {
            libc::close(fd);
        }
        if !got_any || read_failed {
            write_all(b"  /proc/self/maps: read failed\n");
            return None;
        }
        scan.finish(&mut sink);
        scan.report_missing(&mut sink);
        Some(scan.hits)
    }

    /// The handler's working buffers, kept off the (possibly small) signal
    /// stack: see [`SCRATCH`].
    struct Scratch {
        line: LineBuf,
        buf: [u8; READ_CHUNK],
        scan: MapsScan,
    }

    /// [`Scratch`] in a static. Shared mutable state, so access is gated by
    /// [`SCRATCH_CLAIMED`].
    struct ScratchCell(std::cell::UnsafeCell<Scratch>);

    // SAFETY: the only access to the inner `Scratch` is in
    // `handle_fatal_signal_info`, and only by the invocation that changed
    // `SCRATCH_CLAIMED` from false to true (an atomic swap); it releases the
    // claim when it no longer touches the scratch. Any other invocation —
    // another thread, or another signal nesting on this one — sees `true` and
    // does not touch it. So at most one `&mut Scratch` exists at a time.
    unsafe impl Sync for ScratchCell {}

    /// The handler's buffers (line, read chunk, maps-scan state, ~1.7 KiB)
    /// live here instead of on the signal stack. Threads that never called
    /// [`prepare_engine_thread`] run the handler on std's own ~8 KiB altstack,
    /// which the kernel's signal frame shares; the review of r092-w6 counted a
    /// dozen such std threads, too many to give each its own 64 KiB stack.
    static SCRATCH: ScratchCell = ScratchCell(std::cell::UnsafeCell::new(Scratch {
        line: LineBuf::new(),
        buf: [0; READ_CHUNK],
        scan: MapsScan::empty(),
    }));

    /// Claim on [`SCRATCH`]: `swap(true)` returning `false` grants it. A
    /// lock-free atomic (no blocking, async-signal-safe); a loser does not wait.
    static SCRATCH_CLAIMED: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// The mapping a target address fell in.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Hit {
        pub(super) start: u64,
        pub(super) end: u64,
        pub(super) readable: bool,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        /// Collecting the line head (`start-end perms offset `).
        Head,
        /// The line matched: echoing its rest.
        Echo,
        /// The line did not match (or was malformed): skipping to newline.
        Skip,
    }

    /// Streaming, allocation-free `/proc/self/maps` matcher. Feed it arbitrary
    /// chunks; it writes each line covering a target as
    /// `  [label 0x…] <line>  (label: mapping+0x…, file offset 0x…)`.
    pub(super) struct MapsScan {
        targets: [(&'static [u8], u64); MAX_TARGETS],
        n_targets: usize,
        pub(super) hits: [Option<Hit>; MAX_TARGETS],
        head: [u8; HEAD_CAP],
        head_len: usize,
        spaces: usize,
        mode: Mode,
        line_mask: u8,
        line_start: u64,
        line_offset: u64,
    }

    impl MapsScan {
        /// A scanner with no targets (the static's initial value).
        pub(super) const fn empty() -> Self {
            Self {
                targets: [(b"", 0); MAX_TARGETS],
                n_targets: 0,
                hits: [None; MAX_TARGETS],
                head: [0; HEAD_CAP],
                head_len: 0,
                spaces: 0,
                mode: Mode::Head,
                line_mask: 0,
                line_start: 0,
                line_offset: 0,
            }
        }

        /// A scanner for up to [`MAX_TARGETS`] `(label, address)` pairs (extra
        /// ones are ignored).
        #[cfg(test)]
        pub(super) fn new(targets: &[(&'static [u8], u64)]) -> Self {
            let mut s = Self::empty();
            s.start(targets);
            s
        }

        /// Resets the scanner in place for a new pass over `targets` (up to
        /// [`MAX_TARGETS`]; extra ones are ignored).
        pub(super) fn start(&mut self, targets: &[(&'static [u8], u64)]) {
            // Field by field, not `*self = Self::empty()`: no temporary copy of
            // the whole scanner on the signal stack.
            self.n_targets = 0;
            self.hits = [None; MAX_TARGETS];
            self.reset();
            for (slot, t) in self.targets.iter_mut().zip(targets) {
                *slot = *t;
                self.n_targets += 1;
            }
        }

        /// Feeds the next chunk of the maps file.
        pub(super) fn feed(&mut self, chunk: &[u8], out: &mut dyn FnMut(&[u8])) {
            let mut echo_from = 0;
            for (i, &b) in chunk.iter().enumerate() {
                match self.mode {
                    Mode::Head => {
                        if b == b'\n' {
                            // A line too short to be a maps line: ignore it.
                            self.reset();
                            continue;
                        }
                        let Some(slot) = self.head.get_mut(self.head_len) else {
                            self.mode = Mode::Skip;
                            continue;
                        };
                        *slot = b;
                        self.head_len += 1;
                        if b == b' ' {
                            self.spaces += 1;
                            if self.spaces == 3 {
                                self.decide(out);
                                echo_from = i + 1;
                            }
                        }
                    }
                    Mode::Echo => {
                        if b == b'\n' {
                            out(chunk.get(echo_from..i).unwrap_or(&[]));
                            self.end_echo(out);
                        }
                    }
                    Mode::Skip => {
                        if b == b'\n' {
                            self.reset();
                        }
                    }
                }
            }
            if self.mode == Mode::Echo {
                out(chunk.get(echo_from..).unwrap_or(&[]));
            }
        }

        /// End of input: closes a matched line that had no trailing newline.
        pub(super) fn finish(&mut self, out: &mut dyn FnMut(&[u8])) {
            if self.mode == Mode::Echo {
                self.end_echo(out);
            }
            self.reset();
        }

        /// A `  [label 0x…] no mapping` line for each target nothing covered.
        pub(super) fn report_missing(&self, out: &mut dyn FnMut(&[u8])) {
            for (i, &(label, addr)) in self.targets.iter().take(self.n_targets).enumerate() {
                if self.hits.get(i).copied().flatten().is_none() {
                    out(b"  [");
                    out(label);
                    out(b" ");
                    emit_hex(out, addr);
                    out(b"] no mapping\n");
                }
            }
        }

        fn reset(&mut self) {
            self.head_len = 0;
            self.spaces = 0;
            self.mode = Mode::Head;
            self.line_mask = 0;
        }

        /// The head is complete: parse it and match the targets.
        fn decide(&mut self, out: &mut dyn FnMut(&[u8])) {
            let head = self.head.get(..self.head_len).unwrap_or(&[]);
            let Some((start, end, readable, offset)) = parse_head(head) else {
                self.mode = Mode::Skip;
                return;
            };
            let mut mask = 0u8;
            for (i, &(_, addr)) in self.targets.iter().take(self.n_targets).enumerate() {
                if addr >= start && addr < end {
                    mask |= 1 << i;
                    if let Some(h) = self.hits.get_mut(i) {
                        *h = Some(Hit {
                            start,
                            end,
                            readable,
                        });
                    }
                }
            }
            if mask == 0 {
                self.mode = Mode::Skip;
                return;
            }
            self.line_mask = mask;
            self.line_start = start;
            self.line_offset = offset;
            out(b"  [");
            let mut first = true;
            for (i, &(label, addr)) in self.targets.iter().take(self.n_targets).enumerate() {
                if mask & (1 << i) != 0 {
                    if !first {
                        out(b", ");
                    }
                    first = false;
                    out(label);
                    out(b" ");
                    emit_hex(out, addr);
                }
            }
            out(b"] ");
            out(head);
            self.mode = Mode::Echo;
        }

        /// The matched line ended: write the per-target offsets and newline.
        fn end_echo(&mut self, out: &mut dyn FnMut(&[u8])) {
            for (i, &(label, addr)) in self.targets.iter().take(self.n_targets).enumerate() {
                if self.line_mask & (1 << i) != 0 {
                    let rel = addr.wrapping_sub(self.line_start);
                    out(b"  (");
                    out(label);
                    out(b": mapping+");
                    emit_hex(out, rel);
                    out(b", file offset ");
                    emit_hex(out, rel.wrapping_add(self.line_offset));
                    out(b")");
                }
            }
            out(b"\n");
            self.reset();
        }
    }

    /// Parses `start-end perms offset ` (the first three fields of a maps
    /// line) into (start, end, readable, offset).
    pub(super) fn parse_head(head: &[u8]) -> Option<(u64, u64, bool, u64)> {
        let mut fields = head.split(|&b| b == b' ');
        let range = fields.next()?;
        let perms = fields.next()?;
        let offset = parse_hex(fields.next()?)?;
        let dash = range.iter().position(|&b| b == b'-')?;
        let start = parse_hex(range.get(..dash)?)?;
        let end = parse_hex(range.get(dash + 1..)?)?;
        if perms.len() != 4 || end < start {
            return None;
        }
        Some((start, end, perms.first() == Some(&b'r'), offset))
    }

    /// Parses 1–16 hex digits (no prefix), case-insensitive.
    pub(super) fn parse_hex(s: &[u8]) -> Option<u64> {
        if s.is_empty() || s.len() > 16 {
            return None;
        }
        let mut v: u64 = 0;
        for &b in s {
            let d = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return None,
            };
            v = (v << 4) | u64::from(d);
        }
        Some(v)
    }

    /// Formats `v` as `0x` + lowercase hex (no leading zeros) into `buf`;
    /// returns the length used (3..=18).
    pub(super) fn fmt_hex(buf: &mut [u8; 18], v: u64) -> usize {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut digits = 1;
        while digits < 16 && v >> (4 * digits) != 0 {
            digits += 1;
        }
        let mut out = buf.iter_mut();
        for b in b"0x" {
            if let Some(slot) = out.next() {
                *slot = *b;
            }
        }
        for k in (0..digits).rev() {
            // `(v >> 4k) & 0xf` < 16: always a valid index, no truncation.
            #[allow(clippy::cast_possible_truncation)]
            let d = DIGITS
                .get(((v >> (4 * k)) & 0xf) as usize)
                .copied()
                .unwrap_or(b'?');
            if let Some(slot) = out.next() {
                *slot = d;
            }
        }
        2 + digits
    }

    /// Writes `v` as `0x…` hex straight to `out` (no line buffer).
    fn emit_hex(out: &mut dyn FnMut(&[u8]), v: u64) {
        let mut tmp = [0u8; 18];
        let n = fmt_hex(&mut tmp, v);
        out(tmp.get(..n).unwrap_or(&[]));
    }

    /// A fixed-size, allocation-free line buffer; pushes past the capacity are
    /// silently truncated.
    pub(super) struct LineBuf {
        buf: [u8; LINE_CAP],
        len: usize,
    }

    impl LineBuf {
        pub(super) const fn new() -> Self {
            Self {
                buf: [0; LINE_CAP],
                len: 0,
            }
        }

        pub(super) fn as_bytes(&self) -> &[u8] {
            self.buf.get(..self.len).unwrap_or(&[])
        }

        pub(super) fn push(&mut self, s: &[u8]) -> &mut Self {
            if let Some(rest) = self.buf.get_mut(self.len..) {
                let n = rest.len().min(s.len());
                if let (Some(dst), Some(src)) = (rest.get_mut(..n), s.get(..n)) {
                    dst.copy_from_slice(src);
                    self.len += n;
                }
            }
            self
        }

        /// Empties the buffer for the next line.
        pub(super) fn clear(&mut self) {
            self.len = 0;
        }

        /// `0x` + lowercase hex, no leading zeros (`0x0` for zero).
        pub(super) fn hex(&mut self, v: u64) -> &mut Self {
            let mut tmp = [0u8; 18];
            let n = fmt_hex(&mut tmp, v);
            self.push(tmp.get(..n).unwrap_or(&[]))
        }

        pub(super) fn dec(&mut self, v: u64) -> &mut Self {
            let mut tmp = [0u8; 20];
            let mut i = tmp.len();
            let mut x = v;
            loop {
                i -= 1;
                // `x % 10` < 10: fits a u8.
                #[allow(clippy::cast_possible_truncation)]
                let d = b'0' + (x % 10) as u8;
                if let Some(slot) = tmp.get_mut(i) {
                    *slot = d;
                }
                x /= 10;
                if x == 0 || i == 0 {
                    break;
                }
            }
            self.push(tmp.get(i..).unwrap_or(&[]))
        }

        pub(super) fn dec_signed(&mut self, v: i64) -> &mut Self {
            if v < 0 {
                self.push(b"-");
            }
            self.dec(v.unsigned_abs())
        }
    }

    // ── Per-thread alternate signal stack ────────────────────────────────

    thread_local! {
        static ENGINE_ALT_STACK: OnceCell<AltStack> = const { OnceCell::new() };
    }

    /// Gives the calling thread its own alternate signal stack (64 KiB plus a
    /// guard page) for the crash handler, so a stack overflow on an engine
    /// thread is still reported. Call it first thing in every engine thread
    /// (the threads that run `OpenVINO` / native inference code). Idempotent
    /// per thread; on failure it logs one WARN and the thread keeps whatever
    /// altstack it had (Rust's std gives spawned threads a small one).
    ///
    /// The stack is released by a thread-local destructor at thread exit,
    /// i.e. after everything the thread's closure owned (pipelines included)
    /// has been dropped — so the engine's teardown runs with it installed.
    pub fn prepare_engine_thread() {
        ENGINE_ALT_STACK.with(|slot| {
            if slot.get().is_some() {
                return;
            }
            if let Some(s) = AltStack::new() {
                let _ = slot.set(s);
            } else {
                tracing::warn!(
                    "crash handler: per-thread sigaltstack setup failed — a stack overflow on \
                     this thread is not reported"
                );
            }
        });
    }

    /// An `mmap`ed alternate signal stack with a `PROT_NONE` guard page at
    /// its low end (stacks grow down), installed for the owning thread.
    struct AltStack {
        base: *mut c_void,
        len: usize,
        sp: *mut c_void,
    }

    impl AltStack {
        fn new() -> Option<Self> {
            // SAFETY: sysconf has no pointer arguments.
            let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
                .ok()
                .filter(|&p| p > 0)?;
            let len = ALT_STACK_SIZE.checked_add(page)?;
            // SAFETY: an anonymous private mapping at a kernel-chosen address
            // touches no existing memory; the result is checked for
            // MAP_FAILED before use.
            let base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_STACK,
                    -1,
                    0,
                )
            };
            if base == libc::MAP_FAILED {
                return None;
            }
            // SAFETY: `base..base+len` is the mapping we just created and own;
            // `page < len`, so both the guard range and `sp` lie inside it.
            // The guard page is never handed out as stack. On any failure we
            // unmap our own mapping and return None (nothing else refers to it).
            unsafe {
                let sp = base.cast::<u8>().add(page).cast::<c_void>();
                if libc::mprotect(base, page, libc::PROT_NONE) != 0 {
                    libc::munmap(base, len);
                    return None;
                }
                let stack = libc::stack_t {
                    ss_sp: sp,
                    ss_flags: 0,
                    ss_size: ALT_STACK_SIZE,
                };
                if libc::sigaltstack(&raw const stack, std::ptr::null_mut()) != 0 {
                    libc::munmap(base, len);
                    return None;
                }
                Some(Self { base, len, sp })
            }
        }
    }

    impl Drop for AltStack {
        fn drop(&mut self) {
            // SAFETY: runs on the owning thread (thread-local destructor), not in
            // signal context, so the thread is not executing on this stack.
            // If the kernel still has this stack installed for the thread we
            // disable it first, so no later signal can land on freed memory;
            // then we unmap our own mapping (created in `new`, unmapped once).
            unsafe {
                let mut cur: libc::stack_t = std::mem::zeroed();
                if libc::sigaltstack(std::ptr::null(), &raw mut cur) == 0
                    && cur.ss_sp == self.sp
                    && cur.ss_flags & libc::SS_DISABLE == 0
                {
                    let off = libc::stack_t {
                        ss_sp: std::ptr::null_mut(),
                        ss_flags: libc::SS_DISABLE,
                        ss_size: 0,
                    };
                    libc::sigaltstack(&raw const off, std::ptr::null_mut());
                }
                libc::munmap(self.base, self.len);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        #![allow(clippy::unwrap_used)]
        use super::*;

        fn run_scan(
            targets: &[(&'static [u8], u64)],
            chunks: &[&[u8]],
        ) -> (String, [Option<Hit>; MAX_TARGETS]) {
            let mut out: Vec<u8> = Vec::new();
            let mut scan = MapsScan::new(targets);
            {
                let mut sink = |b: &[u8]| out.extend_from_slice(b);
                for c in chunks {
                    scan.feed(c, &mut sink);
                }
                scan.finish(&mut sink);
                scan.report_missing(&mut sink);
            }
            (String::from_utf8_lossy(&out).into_owned(), scan.hits)
        }

        const MAPS: &[u8] = b"5555a000-5555b000 r--p 00000000 103:02 1234   /usr/bin/rv\n\
5555b000-5555f000 r-xp 00001000 103:02 1234   /usr/bin/rv\n\
7ffd0000-7ffd2000 rw-p 00000000 00:00 0      [stack]\n\
7f0000000000-7f0000001000 ---p 00000000 00:00 0 \n";

        #[test]
        fn parse_hex_accepts_digits_and_rejects_junk() {
            assert_eq!(parse_hex(b"0"), Some(0));
            assert_eq!(parse_hex(b"7f00ABcd"), Some(0x7f00_abcd));
            assert_eq!(parse_hex(b"ffffffffffffffff"), Some(u64::MAX));
            assert_eq!(parse_hex(b"1ffffffffffffffff"), None);
            assert_eq!(parse_hex(b""), None);
            assert_eq!(parse_hex(b"12g"), None);
        }

        #[test]
        fn parse_head_reads_range_perms_offset() {
            assert_eq!(
                parse_head(b"5555b000-5555f000 r-xp 00001000 "),
                Some((0x5555_b000, 0x5555_f000, true, 0x1000))
            );
            assert_eq!(
                parse_head(b"7f0000000000-7f0000001000 ---p 00000000 "),
                Some((0x7f00_0000_0000, 0x7f00_0000_1000, false, 0))
            );
            assert_eq!(parse_head(b"5555b000 r-xp 00001000 "), None);
            assert_eq!(parse_head(b"5555f000-5555b000 r-xp 0 "), None);
        }

        #[test]
        fn a_covered_address_prints_its_line_with_offsets() {
            let (out, hits) = run_scan(&[(b"rip", 0x5555_b010)], &[MAPS]);
            assert_eq!(
                out,
                "  [rip 0x5555b010] 5555b000-5555f000 r-xp 00001000 103:02 1234   /usr/bin/rv  \
                 (rip: mapping+0x10, file offset 0x1010)\n"
            );
            assert_eq!(
                hits[0],
                Some(Hit {
                    start: 0x5555_b000,
                    end: 0x5555_f000,
                    readable: true
                })
            );
        }

        #[test]
        fn an_uncovered_address_says_no_mapping() {
            let (out, hits) = run_scan(&[(b"si_addr", 0)], &[MAPS]);
            assert_eq!(out, "  [si_addr 0x0] no mapping\n");
            assert_eq!(hits[0], None);
        }

        #[test]
        fn end_is_exclusive_and_two_targets_share_a_line() {
            let (out, hits) = run_scan(
                &[
                    (b"rip", 0x5555_f000),
                    (b"rsp", 0x7ffd_1ff8),
                    (b"si_addr", 0x7ffd_0000),
                ],
                &[MAPS],
            );
            assert!(out.contains("[rsp 0x7ffd1ff8, si_addr 0x7ffd0000] 7ffd0000-7ffd2000 rw-p"));
            assert!(out.contains("(rsp: mapping+0x1ff8, file offset 0x1ff8)"));
            assert!(out.contains("[rip 0x5555f000] no mapping"));
            assert_eq!(hits[0], None);
            assert!(hits[1].is_some_and(|h| h.readable && h.end == 0x7ffd_2000));
        }

        #[test]
        fn lines_split_across_any_chunk_boundary_parse_the_same() {
            let (whole, _) = run_scan(&[(b"rip", 0x5555_b010), (b"x", 0x7f00_0000_0800)], &[MAPS]);
            assert!(whole.contains("---p"), "{whole}");
            for cut in 1..MAPS.len() {
                let (a, b) = MAPS.split_at(cut);
                let (split, _) =
                    run_scan(&[(b"rip", 0x5555_b010), (b"x", 0x7f00_0000_0800)], &[a, b]);
                assert_eq!(split, whole, "cut at {cut}");
            }
            // Byte by byte.
            let bytes: Vec<&[u8]> = MAPS.chunks(1).collect();
            let (single, _) = run_scan(&[(b"rip", 0x5555_b010), (b"x", 0x7f00_0000_0800)], &bytes);
            assert_eq!(single, whole);
        }

        #[test]
        fn a_last_line_without_newline_is_closed() {
            let (out, _) = run_scan(&[(b"rip", 0x10)], &[b"0-100 r-xp 00000000 00:00 0 [anon]"]);
            assert_eq!(
                out,
                "  [rip 0x10] 0-100 r-xp 00000000 00:00 0 [anon]  (rip: mapping+0x10, file offset 0x10)\n"
            );
        }

        #[test]
        fn malformed_and_overlong_heads_are_skipped() {
            let long = [b'1'; 200];
            let mut input = Vec::new();
            input.extend_from_slice(&long);
            input.extend_from_slice(b" r-xp 0 x\nshort\n0-100 r-xp 0 00:00 0 ok\n");
            let (out, _) = run_scan(&[(b"rip", 0x20)], &[&input]);
            assert_eq!(
                out,
                "  [rip 0x20] 0-100 r-xp 0 00:00 0 ok  (rip: mapping+0x20, file offset 0x20)\n"
            );
        }

        #[test]
        fn line_buf_formats_hex_dec_and_truncates() {
            let mut l = LineBuf::new();
            l.hex(0)
                .push(b" ")
                .hex(0xdead_beef)
                .push(b" ")
                .hex(u64::MAX);
            assert_eq!(l.as_bytes(), b"0x0 0xdeadbeef 0xffffffffffffffff");
            let mut l = LineBuf::new();
            l.dec(0)
                .push(b" ")
                .dec(u64::MAX)
                .push(b" ")
                .dec_signed(-6)
                .push(b" ")
                .dec_signed(i64::MIN);
            assert_eq!(
                l.as_bytes(),
                b"0 18446744073709551615 -6 -9223372036854775808"
            );
            let mut l = LineBuf::new();
            for _ in 0..100 {
                l.push(b"abcd");
            }
            l.hex(0x1234);
            assert_eq!(l.as_bytes().len(), LINE_CAP);
        }

        #[test]
        fn si_codes_are_named_per_signal() {
            assert!(si_code_name(libc::SIGSEGV, 1).starts_with("SEGV_MAPERR"));
            assert!(si_code_name(libc::SIGSEGV, 2).starts_with("SEGV_ACCERR"));
            assert!(si_code_name(libc::SIGBUS, 2).starts_with("BUS_ADRERR"));
            assert!(si_code_name(libc::SIGILL, 1).starts_with("ILL_ILLOPC"));
            assert!(si_code_name(libc::SIGABRT, -6).starts_with("SI_TKILL"));
            assert!(si_code_name(libc::SIGSEGV, 0x80).starts_with("SI_KERNEL"));
            assert!(si_code_name(libc::SIGSEGV, 0).starts_with("SI_USER"));
            assert_eq!(si_code_name(libc::SIGABRT, 3), "unrecognised");
        }

        /// N3: the backtrace is skipped only when the maps pass ran and found
        /// RIP unreadable; unreadable maps leave it unknown (backtrace runs).
        #[test]
        fn pc_mapping_is_unreadable_only_when_the_scan_ran() {
            let hit = |readable| {
                Some(Hit {
                    start: 0,
                    end: 0x1000,
                    readable,
                })
            };
            assert_eq!(classify_pc(false, None), PcMapping::NotDecoded);
            assert_eq!(classify_pc(true, None), PcMapping::Unknown);
            assert_eq!(
                classify_pc(true, Some([None; MAX_TARGETS])),
                PcMapping::Unreadable
            );
            assert_eq!(
                classify_pc(true, Some([hit(false), None, None])),
                PcMapping::Unreadable
            );
            assert_eq!(
                classify_pc(true, Some([hit(true), None, None])),
                PcMapping::Readable
            );
        }

        #[test]
        fn read_word_reads_mapped_memory_and_reports_efault_otherwise() {
            let x: u64 = 0x1122_3344_5566_7788;
            assert_eq!(read_word(std::ptr::addr_of!(x) as u64), Ok(x));
            assert_eq!(read_word(0x8), Err(libc::EFAULT));
            // A PROT_NONE page (an mprotect-style guard) is not readable either.
            // SAFETY: a fresh anonymous mapping, unmapped at the end; never
            // dereferenced.
            unsafe {
                let p = libc::mmap(
                    std::ptr::null_mut(),
                    4096,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                );
                assert_ne!(p, libc::MAP_FAILED);
                assert_eq!(read_word(p as u64), Err(libc::EFAULT));
                libc::munmap(p, 4096);
            }
        }

        #[test]
        fn fault_address_is_valid_only_for_real_faults() {
            assert!(fault_address_valid(libc::SIGSEGV, SEGV_MAPERR));
            assert!(fault_address_valid(libc::SIGBUS, BUS_ADRERR));
            assert!(!fault_address_valid(libc::SIGSEGV, SI_KERNEL));
            assert!(!fault_address_valid(libc::SIGSEGV, SI_TKILL));
            assert!(!fault_address_valid(libc::SIGABRT, SI_TKILL));
            assert!(!fault_address_valid(libc::SIGABRT, 1));
        }

        #[test]
        fn page_fault_error_codes_decode() {
            assert!(
                describe_fault(14, 0x14, false).starts_with("instruction fetch, page not present")
            );
            assert!(
                describe_fault(14, 0x4, true).starts_with("instruction fetch, page not present")
            );
            assert!(describe_fault(14, 0x15, false).starts_with("instruction fetch, protection"));
            assert!(describe_fault(14, 0x4, false).starts_with("data read, page not present"));
            assert!(describe_fault(14, 0x6, false).starts_with("data write, page not present"));
            assert!(describe_fault(14, 0x7, false).starts_with("data write, protection"));
            assert!(describe_fault(13, 0, false).starts_with("not a page fault"));
            assert_eq!(
                trap_name(13),
                "#GP general protection, e.g. a non-canonical address"
            );
        }

        #[test]
        fn prepare_engine_thread_installs_and_releases_an_altstack() {
            std::thread::spawn(|| {
                prepare_engine_thread();
                prepare_engine_thread(); // idempotent
                // SAFETY: an all-zero stack_t is a valid value; sigaltstack
                // only writes the current setting into `cur`.
                let mut cur: libc::stack_t = unsafe { std::mem::zeroed() };
                // SAFETY: see above — query only (null new stack).
                let rc = unsafe { libc::sigaltstack(std::ptr::null(), &raw mut cur) };
                assert_eq!(rc, 0);
                assert_eq!(cur.ss_flags & libc::SS_DISABLE, 0);
                assert_eq!(cur.ss_size, ALT_STACK_SIZE);
                let ours = ENGINE_ALT_STACK.with(|s| s.get().map(|a| a.sp));
                assert_eq!(ours, Some(cur.ss_sp));
            })
            .join()
            .unwrap();
        }

        /// Dropping the stack (what the thread-local destructor does at thread
        /// exit) disables it for the thread. That it is also unmapped is checked
        /// in a single-threaded child (`tests/crash_handler.rs`,
        /// `an_engine_altstack_is_unmapped_when_its_thread_exits`): here a
        /// parallel test could map into the freed range.
        #[test]
        fn dropping_an_altstack_disables_it() {
            std::thread::spawn(|| {
                let a = AltStack::new().unwrap();
                let sp = a.sp;
                drop(a);
                // SAFETY: an all-zero stack_t is a valid value; query only.
                let mut cur: libc::stack_t = unsafe { std::mem::zeroed() };
                // SAFETY: query only (null new stack).
                assert_eq!(
                    unsafe { libc::sigaltstack(std::ptr::null(), &raw mut cur) },
                    0
                );
                assert!(cur.ss_flags & libc::SS_DISABLE != 0 || cur.ss_sp != sp);
            })
            .join()
            .unwrap();
        }
    }
}
