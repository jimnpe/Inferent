//! Persistent, deterministic scoped worker pool for zero-overhead SIMD row-chunk parallelism.
//!
//! Eliminates per-projection `std::thread::scope` (`pthread_create` / `pthread_join`) overhead
//! across transformer forward passes (~200+ projections per token) while preserving bit-identical
//! chunking and strict lifetime safety.

#![allow(unsafe_code)]

use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

struct SharedJob {
    /// Type-erased pointer to the invocation trampoline closure.
    /// Valid strictly while `st.job.is_some()` or `active_workers > 0`.
    run_fn: unsafe fn(*const (), usize),
    ctx_ptr: *const (),
    total_chunks: usize,
    next_chunk: AtomicUsize,
    completed_chunks: AtomicUsize,
    active_workers: AtomicUsize,
    panicked: AtomicBool,
}

// SAFETY: `SharedJob` is only populated while the caller is blocked waiting for
// `st.job == None && completed_chunks == total_chunks && active_workers == 0`,
// and the underlying closure is `Sync` and chunks are disjoint `&mut [T]` slices.
unsafe impl Sync for SharedJob {}
// SAFETY: `SharedJob` contains only atomics and read-only pointers valid across threads while active.
unsafe impl Send for SharedJob {}

struct PoolState {
    generation: u64,
    job: Option<*const SharedJob>,
}

// SAFETY: `*const SharedJob` points to a stack-pinned `SharedJob` on the caller thread
// that remains alive until `st.job == None` and `active_workers == 0`.
unsafe impl Send for PoolState {}

struct WorkerPool {
    /// Serializes top-level parallel dispatches; nested calls execute inline to avoid deadlock.
    dispatch_lock: Mutex<()>,
    state: Arc<(Mutex<PoolState>, Condvar)>,
    done_cv: Arc<(Mutex<()>, Condvar)>,
    worker_count: usize,
}

impl WorkerPool {
    fn new(max_threads: usize) -> Self {
        let total_threads = max_threads.clamp(1, 8);
        let worker_count = total_threads.saturating_sub(1);
        let state = Arc::new((
            Mutex::new(PoolState {
                generation: 0,
                job: None,
            }),
            Condvar::new(),
        ));
        let done_cv = Arc::new((Mutex::new(()), Condvar::new()));

        for idx in 0..worker_count {
            let st = Arc::clone(&state);
            let done = Arc::clone(&done_cv);
            let _ = std::thread::Builder::new()
                .name(format!("inferent-simd-{idx}"))
                .spawn(move || worker_loop(st, done));
        }

        Self {
            dispatch_lock: Mutex::new(()),
            state,
            done_cv,
            worker_count,
        }
    }

    fn total_threads(&self) -> usize {
        self.worker_count + 1
    }

    fn dispatch(&self, total_chunks: usize, f: &(dyn Fn(usize) + Sync)) {
        if total_chunks <= 1 || self.worker_count == 0 {
            for idx in 0..total_chunks {
                f(idx);
            }
            return;
        }

        // If another thread (or a nested call on this thread) already holds the pool,
        // execute inline deterministically without blocking or deadlocking.
        let Ok(_guard) = self.dispatch_lock.try_lock() else {
            for idx in 0..total_chunks {
                f(idx);
            }
            return;
        };

        unsafe fn trampoline(ctx: *const (), chunk_idx: usize) {
            // SAFETY: `ctx` is a valid pointer to `&(dyn Fn(usize) + Sync)` for the
            // entire duration of `dispatch`.
            let f_ref: &&(dyn Fn(usize) + Sync) =
                unsafe { &*(ctx as *const &(dyn Fn(usize) + Sync)) };
            f_ref(chunk_idx);
        }

        let job = SharedJob {
            run_fn: trampoline,
            ctx_ptr: (&f as *const &(dyn Fn(usize) + Sync)) as *const (),
            total_chunks,
            next_chunk: AtomicUsize::new(0),
            completed_chunks: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        };
        let job_ptr: *const SharedJob = &job;

        // Publish job and wake all persistent workers.
        {
            let (lock, cv) = &*self.state;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some(job_ptr);
            st.generation = st.generation.wrapping_add(1);
            cv.notify_all();
        }

        // Caller thread participates as worker 0 for zero wasted core time.
        let mut caller_panic = None;
        loop {
            let idx = job.next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx >= total_chunks {
                break;
            }
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f(idx))) {
                job.panicked.store(true, Ordering::Release);
                if caller_panic.is_none() {
                    caller_panic = Some(payload);
                }
            }
            job.completed_chunks.fetch_add(1, Ordering::AcqRel);
        }

        // Revoke publication under `state` lock BEFORE waiting so no sleeping worker can
        // acquire `job_ptr` after this point. Any worker that already acquired `job_ptr`
        // incremented `active_workers` while holding `state` lock.
        {
            let (lock, _) = &*self.state;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.job = None;
        }

        // Wait until all chunks are complete AND every worker that saw `job_ptr` has
        // finished touching `job` (`active_workers == 0`).
        if job.completed_chunks.load(Ordering::Acquire) < total_chunks
            || job.active_workers.load(Ordering::Acquire) > 0
        {
            let (dlock, dcv) = &*self.done_cv;
            let mut g = dlock.lock().unwrap_or_else(|e| e.into_inner());
            while job.completed_chunks.load(Ordering::Acquire) < total_chunks
                || job.active_workers.load(Ordering::Acquire) > 0
            {
                g = dcv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }

        if let Some(payload) = caller_panic {
            resume_unwind(payload);
        }
        if job.panicked.load(Ordering::Acquire) {
            panic!("inferent SIMD worker panicked during parallel chunk execution");
        }
    }
}

fn worker_loop(state: Arc<(Mutex<PoolState>, Condvar)>, done_cv: Arc<(Mutex<()>, Condvar)>) {
    let mut seen_gen = 0u64;
    loop {
        let job_ptr = {
            let (lock, cv) = &*state;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            while st.generation == seen_gen || st.job.is_none() {
                st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            seen_gen = st.generation;
            let ptr = st.job.expect("checked is_some");
            // SAFETY: While holding `state` lock with `st.job == Some(ptr)`, caller cannot
            // proceed past `st.job = None` until we release `state` lock, and then caller
            // waits for `active_workers == 0`.
            unsafe { (*ptr).active_workers.fetch_add(1, Ordering::AcqRel) };
            ptr
        };

        // SAFETY: `active_workers >= 1` guarantees `job_ptr` stays alive until we decrement it.
        let job = unsafe { &*job_ptr };
        let total_chunks = job.total_chunks;
        loop {
            let idx = job.next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx >= total_chunks {
                break;
            }
            if catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: `job.ctx_ptr` points to a `Sync` closure alive until `active_workers == 0`.
                unsafe { (job.run_fn)(job.ctx_ptr, idx) };
            }))
            .is_err()
            {
                job.panicked.store(true, Ordering::Release);
            }
            job.completed_chunks.fetch_add(1, Ordering::AcqRel);
        }

        // Release our reference to `job` — do NOT dereference `job` after this decrement!
        let prev = job.active_workers.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            let (dlock, dcv) = &*done_cv;
            let _g = dlock.lock().unwrap_or_else(|e| e.into_inner());
            dcv.notify_one();
        }
    }
}

fn global_pool() -> &'static WorkerPool {
    static POOL: OnceLock<WorkerPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        WorkerPool::new(cores)
    })
}

/// Returns the active thread count of the global persistent SIMD worker pool (`1..=8`).
#[inline]
pub fn pool_threads() -> usize {
    global_pool().total_threads()
}

/// Executes `f(start_index, chunk)` across non-overlapping `chunk_len`-sized mutable slices of
/// `slice` using the persistent worker pool.
pub fn parallel_for_chunks_mut<T, F>(slice: &mut [T], chunk_len: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let len = slice.len();
    if len == 0 {
        return;
    }
    let step = chunk_len.max(1);
    let total_chunks = len.div_ceil(step);
    if total_chunks <= 1 {
        f(0, slice);
        return;
    }

    struct RawSlicePtr<T>(*mut T);
    impl<T> RawSlicePtr<T> {
        #[inline]
        fn ptr(&self) -> *mut T {
            self.0
        }
    }
    // SAFETY: Each chunk index `0..total_chunks` accesses a strictly disjoint range
    // `[chunk_idx * step .. min((chunk_idx + 1) * step, len))` of `slice`.
    unsafe impl<T: Send> Sync for RawSlicePtr<T> {}

    let base = RawSlicePtr(slice.as_mut_ptr());
    let task = |chunk_idx: usize| {
        let start = chunk_idx * step;
        let count = (len - start).min(step);
        // SAFETY: Disjoint range within `slice`, which outlives `dispatch`.
        let chunk = unsafe { std::slice::from_raw_parts_mut(base.ptr().add(start), count) };
        f(start, chunk);
    };
    global_pool().dispatch(total_chunks, &task);
}
