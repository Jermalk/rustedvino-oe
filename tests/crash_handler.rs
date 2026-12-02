// ============================================================
// tests/crash_handler.rs — W6a crash-handler diagnostics, end to end
// ============================================================
// The crash runs in a child process: this test binary re-executes itself
// (`current_exe()`) with `RV_CRASH_HANDLER_CHILD` set and `--exact` on one
// of the `crash_child_*` tests below, which installs the real handler and
// faults on a named thread. Without the env var those child tests return at
// once (they pass as no-ops in a normal run). The child sets RLIMIT_CORE 0
// and PR_SET_DUMPABLE 0 first, so no core file or crash report is left.
// ============================================================
#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::os::unix::process::ExitStatusExt;
use std::process::Command;

const CHILD_ENV: &str = "RV_CRASH_HANDLER_CHILD";
const THREAD_NAME: &str = "rv-crash-probe";

/// In the child: no core dump, no crash report, then the real handler.
fn child_setup() {
    let zero = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: plain syscalls on this (child) process with a valid rlimit.
    unsafe {
        assert_eq!(libc::setrlimit(libc::RLIMIT_CORE, &raw const zero), 0);
        assert_eq!(libc::prctl(libc::PR_SET_DUMPABLE, 0), 0);
    }
    rustedvino::crash_handler::install();
}

fn crash_on_named_thread(f: fn()) {
    crash_on_thread(f, true);
}

/// `prepared` = the thread calls `prepare_engine_thread` (64 KiB altstack);
/// otherwise the handler runs on whatever altstack std gave the thread
/// (SIGSTKSZ-class, about 8 KiB) — the case of every non-engine thread.
fn crash_on_thread(f: fn(), prepared: bool) {
    child_setup();
    let t = std::thread::Builder::new()
        .name(THREAD_NAME.to_owned())
        .spawn(move || {
            if prepared {
                rustedvino::crash_handler::prepare_engine_thread();
            }
            f();
        })
        .unwrap();
    let _ = t.join();
    panic!("the child survived its fault");
}

#[test]
fn crash_child_null_read() {
    if std::env::var(CHILD_ENV).as_deref() != Ok("null_read") {
        return;
    }
    crash_on_named_thread(null_page_read);
}

fn null_page_read() {
    // Address 0x8 — a field read through a null struct pointer. Not 0
    // itself: debug builds' `read_volatile` precondition check would
    // abort (SIGABRT) on a literal null before the load ever ran.
    let p = std::hint::black_box(std::ptr::null::<u64>().wrapping_add(1));
    // SAFETY: not sound on purpose — this child exists to fault here.
    let v = unsafe { std::ptr::read_volatile(p) };
    std::hint::black_box(v);
}

#[test]
fn crash_child_null_read_unprepared() {
    if std::env::var(CHILD_ENV).as_deref() != Ok("null_read_unprepared") {
        return;
    }
    crash_on_thread(null_page_read, false);
}

#[test]
fn crash_child_freed_code() {
    if std::env::var(CHILD_ENV).as_deref() != Ok("freed_code") {
        return;
    }
    crash_on_named_thread(|| {
        // The W6 signature: a call into code that was mapped and is gone.
        // SAFETY: not sound on purpose — map one page, unmap it, call it.
        unsafe {
            let page = libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(page, libc::MAP_FAILED);
            assert_eq!(libc::munmap(page, 4096), 0);
            let f: extern "C" fn() = std::mem::transmute(std::hint::black_box(page));
            f();
        }
    });
}

/// Runs one child test and returns its stderr; asserts it died of SIGSEGV
/// (the handler re-raises through the default disposition).
fn run_child(mode: &str, test: &str) -> String {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, mode)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    // Echoed for the test log (visible with --nocapture).
    eprintln!("---- child {mode} stderr ----\n{stderr}---- end ----");
    assert_eq!(
        out.status.signal(),
        Some(libc::SIGSEGV),
        "status {:?}\n{stderr}",
        out.status
    );
    assert!(!out.status.core_dumped(), "a core was dumped\n{stderr}");
    stderr
}

#[test]
fn a_null_read_on_a_named_thread_is_reported() {
    let e = run_child("null_read", "crash_child_null_read");
    assert!(
        e.contains("=== RustedVINO: fatal signal received ==="),
        "{e}"
    );
    assert!(e.contains("signal 11 (SIGSEGV"), "{e}");
    assert!(
        e.contains("si_code 1 (SEGV_MAPERR — address not mapped) si_addr 0x8"),
        "{e}"
    );
    assert!(e.contains(&format!("name \"{THREAD_NAME}\"")), "{e}");
    assert!(e.contains("fault: data read, page not present"), "{e}");
    assert!(e.contains("  [si_addr 0x8] no mapping"), "{e}");
    // RIP lies in this test executable's text, RSP in a readable stack.
    let exe = std::env::current_exe().unwrap();
    let exe_name = exe.file_name().unwrap().to_string_lossy().into_owned();
    let rip_line = e
        .lines()
        .find(|l| l.starts_with("  [rip "))
        .unwrap_or_default();
    assert!(
        rip_line.contains(" r-xp ") && rip_line.contains(&exe_name),
        "{e}"
    );
    assert!(e.contains("*(rsp) 0x"), "{e}");
    // The pre-existing backtrace still follows.
    let bt = e.find("backtrace:\n").unwrap();
    assert!(e[bt..].contains("crash_handler"), "{e}");
    assert!(
        e.ends_with("=== RustedVINO: end of crash report ===\n"),
        "{e}"
    );
}

/// The handler's stack footprint fits std's own small per-thread altstack
/// (threads that never call `prepare_engine_thread`): the full report,
/// backtrace and end line included, still comes out.
#[test]
fn a_fault_on_a_thread_without_the_engine_altstack_is_fully_reported() {
    let e = run_child("null_read_unprepared", "crash_child_null_read_unprepared");
    assert!(
        e.contains("si_code 1 (SEGV_MAPERR — address not mapped) si_addr 0x8"),
        "{e}"
    );
    assert!(e.contains(&format!("name \"{THREAD_NAME}\"")), "{e}");
    assert!(e.contains("  [si_addr 0x8] no mapping"), "{e}");
    let bt = e.find("backtrace:\n").unwrap();
    assert!(e[bt..].contains("crash_handler"), "{e}");
    assert!(
        e.ends_with("=== RustedVINO: end of crash report ===\n"),
        "{e}"
    );
}

#[test]
fn a_call_into_unmapped_code_is_reported_as_an_instruction_fetch() {
    let e = run_child("freed_code", "crash_child_freed_code");
    assert!(e.contains("si_code 1 (SEGV_MAPERR"), "{e}");
    assert!(e.contains(&format!("name \"{THREAD_NAME}\"")), "{e}");
    assert!(
        e.contains("fault: instruction fetch, page not present"),
        "{e}"
    );
    // RIP == si_addr, both unmapped; the return address is in the test exe.
    let rip = e.lines().find(|l| l.starts_with("rip ")).unwrap();
    let rip_val = rip.split_whitespace().nth(1).unwrap();
    assert!(e.contains(&format!("si_addr {rip_val}")), "{e}");
    assert!(e.contains(&format!("  [rip {rip_val}] no mapping")), "{e}");
    assert!(
        e.contains(&format!("  [si_addr {rip_val}] no mapping")),
        "{e}"
    );
    let exe = std::env::current_exe().unwrap();
    let exe_name = exe.file_name().unwrap().to_string_lossy().into_owned();
    let ret_line = e
        .lines()
        .find(|l| l.starts_with("  [*(rsp) "))
        .unwrap_or_default();
    assert!(
        ret_line.contains(" r-xp ") && ret_line.contains(&exe_name),
        "{e}"
    );
    assert!(e.contains("(the caller's return address"), "{e}");
    // R5 (owner 2026-11-27): no backtrace attempt on an unreadable PC (the
    // unwinder would fault there); the report still ends, and the original
    // fault re-runs under the default action (run_child: signal 11, no core).
    assert!(
        e.contains("backtrace skipped: PC not in a readable mapping\n"),
        "{e}"
    );
    assert!(!e.contains("backtrace:\n"), "{e}");
    assert!(
        e.ends_with("=== RustedVINO: end of crash report ===\n"),
        "{e}"
    );
}

#[test]
fn crash_child_stack_overflow() {
    if std::env::var(CHILD_ENV).as_deref() != Ok("stack_overflow") {
        return;
    }
    crash_on_named_thread(|| {
        std::hint::black_box(recurse(0));
    });
}

/// Unbounded recursion (not a tail call: the result is used after the call)
/// with a 1 KiB frame, until the thread's stack guard page is hit.
fn recurse(depth: u64) -> u64 {
    let pad = std::hint::black_box([0u8; 1024]);
    if std::hint::black_box(depth) == u64::MAX {
        return 0;
    }
    recurse(depth + 1).wrapping_add(u64::from(pad[0]))
}

/// What the per-thread altstack is for: a stack overflow on a prepared
/// thread is still reported, the fault address in the stack's guard page.
/// The guard shows as its own `---p` line only when glibc made it with
/// `mprotect`; glibc 2.43 on kernel 7.0 uses `MADV_GUARD_INSTALL`, which
/// leaves it inside the `rw-p` stack mapping (observed), so the test accepts
/// either. `*(rsp)` may or may not be readable; either way the report must
/// continue to the backtrace and the end line (a plain load there used to
/// fault again and cut it).
#[test]
fn a_stack_overflow_on_a_prepared_thread_is_reported() {
    let e = run_child("stack_overflow", "crash_child_stack_overflow");
    assert!(e.contains("signal 11 (SIGSEGV"), "{e}");
    assert!(e.contains(&format!("name \"{THREAD_NAME}\"")), "{e}");
    let addr_line = e
        .lines()
        .find(|l| l.starts_with("  [") && l.contains("si_addr 0x"))
        .unwrap_or_default();
    assert!(
        addr_line.contains(" ---p ") || addr_line.contains(" rw-p "),
        "si_addr not in the stack or its guard\n{e}"
    );
    // Either outcome is fine; what matters is that the report goes on.
    assert!(
        e.contains("*(rsp) 0x") || e.contains("*(rsp) not read (process_vm_readv errno "),
        "{e}"
    );
    assert!(e.contains("backtrace:\n"), "{e}");
    assert!(
        e.ends_with("=== RustedVINO: end of crash report ===\n"),
        "{e}"
    );
}

/// The calling thread's alternate signal stack size, 0 when it has none.
fn altstack_size() -> usize {
    // SAFETY: an all-zero stack_t is a valid value; sigaltstack only writes
    // the current setting into it (null new stack: query only).
    let mut cur: libc::stack_t = unsafe { std::mem::zeroed() };
    // SAFETY: see above.
    assert_eq!(
        unsafe { libc::sigaltstack(std::ptr::null(), &raw mut cur) },
        0
    );
    if cur.ss_flags & libc::SS_DISABLE != 0 {
        0
    } else {
        cur.ss_size
    }
}

/// The server runtime's worker and blocking-pool threads get the crash
/// handler's 64 KiB altstack (`on_thread_start` in `server_runtime_builder`).
#[test]
fn server_runtime_threads_get_the_engine_altstack() {
    let rt = rustedvino::startup::server_runtime_builder()
        .worker_threads(1)
        .build()
        .unwrap();
    let worker = rt.block_on(async { tokio::spawn(async { altstack_size() }).await.unwrap() });
    let blocking = rt.block_on(async { tokio::task::spawn_blocking(altstack_size).await.unwrap() });
    assert_eq!(worker, 64 * 1024);
    assert_eq!(blocking, 64 * 1024);
}

const UNMAPPED_MARKER: &str = "ALTSTACK-UNMAPPED-OK";

/// Child (no crash): a thread prepares the engine altstack and exits; after
/// the join its range must be unmapped. Run alone in its own process
/// (`--test-threads=1`, nothing else mapping), so no other thread can map
/// into the freed range between the exit and the check.
#[test]
fn crash_child_altstack_release() {
    if std::env::var(CHILD_ENV).as_deref() != Ok("altstack_release") {
        return;
    }
    let (sp, size) = std::thread::spawn(|| {
        rustedvino::crash_handler::prepare_engine_thread();
        // SAFETY: an all-zero stack_t is a valid value; query only.
        let mut cur: libc::stack_t = unsafe { std::mem::zeroed() };
        // SAFETY: query only (null new stack).
        assert_eq!(
            unsafe { libc::sigaltstack(std::ptr::null(), &raw mut cur) },
            0
        );
        assert_eq!(cur.ss_size, 64 * 1024);
        (cur.ss_sp as usize, cur.ss_size)
    })
    .join()
    .unwrap();
    // msync on a range that is no longer mapped fails with ENOMEM.
    // SAFETY: msync only inspects the range; it touches no memory.
    let rc = unsafe { libc::msync(sp as *mut libc::c_void, size, libc::MS_ASYNC) };
    assert_eq!(rc, -1);
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ENOMEM)
    );
    eprintln!("{UNMAPPED_MARKER}");
}

/// The thread-local destructor unmaps the engine altstack at thread exit.
#[test]
fn an_engine_altstack_is_unmapped_when_its_thread_exits() {
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "crash_child_altstack_release",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "altstack_release")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "status {:?}\n{stderr}", out.status);
    assert!(stderr.contains(UNMAPPED_MARKER), "{stderr}");
}
