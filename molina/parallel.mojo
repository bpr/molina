# ===----------------------------------------------------------------------=== #
# molina: linear algebra in Mojo (sparse and dense matrices, direct and
# iterative solvers, eigensolvers, multigrid), split from MojoDEC.
# ===----------------------------------------------------------------------=== #
"""
Parallel loops (`molina.parallel`).
===================================
`parallel_ranges` splits a loop into one chunk per logical core (per
physical core for loops marked `memory_bound`, such as sparse
matrix-vector products) and runs them on molina's own thread pool:
POSIX threads, started on first use (one fewer than the chunks; the
calling thread runs chunks too) and kept for the life of the process.
Idle workers poll for the next loop for 100 microseconds, then sleep on
a condition variable. A call on warm workers costs 1 to 3 microseconds,
on sleeping ones about 5 to 8 (MAX's `parallelize`, used before, 12 to
130), so loops of a few microseconds' work can run in parallel; loops
below a caller-chosen size still run serially on the calling thread. The
pool calls only POSIX functions, so the same code runs on Linux and
macOS, on x86-64 and ARM.

```mojo
var out = List[Float64](length=n, fill=0)
var op = out.unsafe_ptr()

def body(chunk: Int, lo: Int, hi: Int) {op}:
    for i in range(lo, hi):
        op.unsafe_offset(i)[] = Float64(i) * 2

parallel_ranges(n, 50_000, body)
```

Setting the environment variable `MOLINA_NUM_THREADS` to a positive
integer caps the number of chunks (so `MOLINA_NUM_THREADS=1` runs every
loop serially, as single-threaded benchmarks need); unset, or not a
positive integer, it leaves one chunk per logical (or physical) core.

The body must not raise, and chunks must write to disjoint memory. A loop
that can fail records it at its chunk index (there are `num_chunks(n,
serial_below)` of them) and raises after `parallel_ranges` returns.
Chunks are claimed in index order by whichever thread is free, so a body
may wait for a lower chunk's work but never for a higher one's. A loop
started while another runs (from inside a body, or from a second
thread) runs its chunks serially on the calling thread. Workers keep
the default floating-point environment, as the calling thread does
(subnormals are not flushed to zero), so a loop whose chunks own their
outputs gives the serial loop's bits.

Disjoint is not enough for scratch space a body writes in its inner loop:
two chunks' small lists can share a cache line, and every write then
takes the line from the other core (false sharing; it made the 3D dual
walk slower on two threads than on one). Allocate it with
`chunk_scratch`, which leaves room after the list.
"""

from std.atomic import Atomic
from std.ffi import _get_global, external_call
from std.math import align_up
from std.memory import OpaquePointer
from std.os import getenv
from std.sys import num_logical_cores, num_physical_cores, size_of
from std.sys._libc import free
from std.time import perf_counter_ns


def num_chunks(n: Int, serial_below: Int, *, memory_bound: Bool = False) -> Int:
    """The number of chunks `parallel_ranges` splits a loop into.

    Args:
        n: The number of iterations.
        serial_below: Loops of fewer iterations run as one chunk.
        memory_bound: Whether the loop is limited by memory bandwidth
            (one chunk per physical core) rather than by arithmetic (one
            per logical core).

    Returns:
        0 when `n <= 0`; 1 when `n < serial_below`; else
        `max_threads(memory_bound=memory_bound)`, at most `n`.
    """
    if n <= 0:
        return 0
    if n < serial_below:
        return 1
    return max(1, min(n, max_threads(memory_bound=memory_bound)))


def max_threads(*, memory_bound: Bool = False) -> Int:
    """The most chunks a parallel loop is split into.

    Args:
        memory_bound: Count physical cores instead of logical ones: a
            second hardware thread on a core speeds up arithmetic but not
            streaming through memory, and its chunk costs a thread.

    Returns:
        The number of logical cores (physical cores when `memory_bound`),
        or the value of the environment variable `MOLINA_NUM_THREADS`
        when it is a smaller positive integer.
    """
    var cores = num_physical_cores() if memory_bound else num_logical_cores()
    var s = getenv("MOLINA_NUM_THREADS")
    if not s:
        return cores
    try:
        var cap = atol(s)
        if cap > 0:
            return min(cap, cores)
    except:
        pass
    return cores


comptime _scratch_pad_bytes = 128
"""Unused bytes after a chunk's scratch list: a cache line on Apple's
processors, and on x86-64 a line with the second one that Intel's spatial
prefetcher fetches."""


def chunk_scratch[T: Copyable](length: Int, fill: T) -> List[T]:
    """Scratch space for one chunk of a parallel loop.

    The list holds `length` copies of `fill` and has at least 128 unused
    bytes of capacity after them. When every chunk's scratch has that
    room, no two chunks' elements share a cache line, so writes in one
    chunk's inner loop do not slow down another's.

    Parameters:
        T: The element type.

    Args:
        length: The number of elements.
        fill: The initial value of each.

    Returns:
        The list (do not grow it past `length`).
    """
    var out = List[T](capacity=length + _scratch_pad_bytes // size_of[T]() + 1)
    for _ in range(length):
        out.append(fill.copy())
    return out^


def parallel_ranges[
    F: def(Int, Int, Int) -> None
](n: Int, serial_below: Int, body: F, *, memory_bound: Bool = False):
    """Run `body(chunk, lo, hi)` over `0..n` split into `num_chunks(n,
    serial_below)` contiguous chunks, in parallel when there is more than
    one.

    Parameters:
        F: The body's closure type.

    Args:
        n: The number of iterations.
        serial_below: Loops of fewer iterations run serially; choose it so
            that they take less than a few hundred microseconds.
        body: Called with each chunk's index and half-open range; must not
            raise.
        memory_bound: Whether the loop is limited by memory bandwidth, as
            for `num_chunks`.
    """
    var chunks = num_chunks(n, serial_below, memory_bound=memory_bound)
    if chunks == 0:
        return
    if chunks == 1:
        body(0, 0, n)
        return

    _run_chunks(n, chunks, body)


# ---- the thread pool
#
# One block of words per process, found by name through the Mojo
# runtime's globals (`_get_global`), whose teardown after `main` stops
# and joins the workers before `mojo run` frees the code they run. A
# loop's chunks are claimed by compare-and-swap on one 64-bit ticket:
# the loop's generation in the high half (which idle workers watch) and
# the next chunk in the low half. A claim that succeeds saw the ticket
# unchanged since it read the loop's fields, and the caller rewrites
# them only after closing the last loop's ticket, so no straggler from
# an earlier loop can run a chunk of the next.


comptime _spin_ns = 100_000
"""How long an idle worker polls for the next loop before sleeping."""

comptime _stack_bytes = 8 << 20
"""A worker's stack: what the main thread has by default. macOS would give
other threads 512 KB, so a body could overflow only when run in parallel."""

comptime _ticket = 0
"""The loop's generation (high 32 bits) and its next unclaimed chunk
(low 32 bits)."""
comptime _done = 128
"""Chunks of the current loop finished."""
comptime _sleepers = 256
"""Workers asleep (or about to be) on `_wakeup`."""
comptime _busy = 264
"""1 while a loop runs; a loop started meanwhile runs serially."""
comptime _workers = 272
"""Threads started."""
comptime _stop = 280
"""1 once the process is exiting: workers return."""
comptime _entry = 384
"""The loop: `_run_chunk[F]`, which runs chunk `c` of the `_Loop` at
`_ctx`, and the number of chunks. Written only while the ticket is
closed."""
comptime _ctx = 392
comptime _chunks = 400
comptime _mutex = 512
"""The `pthread_mutex_t` that `_wakeup` needs."""
comptime _wakeup = 640
"""The `pthread_cond_t` that idle workers sleep on. 128 bytes are kept for
each of the two: the largest is 64 (macOS's mutex)."""
comptime _tids = 768
"""The workers' thread ids, one word each (at most one per logical core)."""

comptime _Entry = def(Int, Int) thin -> None
comptime _Handle = Optional[Pointer[NoneType, MutUnsafeUntrackedOrigin]]
"""The pool as the runtime's globals hold it."""


def _new_pool() -> _Handle:
    """The pool's shared words, zeroed: the hot words on cache lines (and
    prefetched pairs) of their own, then room for a thread id per logical
    core."""
    # `aligned_alloc` may refuse a size that is not a multiple of the
    # alignment (macOS's does)
    var bytes = align_up(_tids + 8 * num_logical_cores(), 128)
    var block = external_call[
        "aligned_alloc", Optional[OpaquePointer[MutUnsafeUntrackedOrigin]]
    ](128, bytes)
    var addr = Int(block.value())
    _ = external_call["memset", OpaquePointer[MutUnsafeUntrackedOrigin]](
        _ptr(addr), Int32(0), bytes
    )
    # Default attributes, passed as such: the standard library declares the
    # argument as a plain pointer, so NULL would clash with it.
    var storage = Array[UInt64, 8](fill=0)
    var attr = _ptr(Int(Pointer(to=storage)))
    _ = external_call["pthread_mutexattr_init", Int32](attr)
    _ = external_call["pthread_mutex_init", Int32](_ptr(addr + _mutex), attr)
    _ = external_call["pthread_mutexattr_destroy", Int32](attr)
    _ = external_call["pthread_condattr_init", Int32](attr)
    _ = external_call["pthread_cond_init", Int32](_ptr(addr + _wakeup), attr)
    _ = external_call["pthread_condattr_destroy", Int32](attr)
    _ = storage^
    return _at[NoneType](addr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()


def _stop_pool(pool: _Handle):
    """Stop and join the workers (the runtime calls this after `main`
    returns, before `mojo run` frees the compiled code they run)."""
    if not pool:
        return
    var p = Int(pool.value())
    Atomic[Int].store(_at[Int](p + _stop), 1)
    var t = _at[UInt64](p + _ticket)
    var gen = ((Atomic[UInt64].load(t) >> 32) + 1) & 0xFFFFFFFF
    Atomic[UInt64].store(t, gen << 32)
    _wake_workers(p)
    for w in range(_at[Int](p + _workers)[]):
        _ = external_call["pthread_join", Int32](
            _at[UInt64](p + _tids + 8 * w)[], Int(0)
        )
    _ = external_call["pthread_cond_destroy", Int32](_ptr(p + _wakeup))
    _ = external_call["pthread_mutex_destroy", Int32](_ptr(p + _mutex))
    # The standard library's, because it declares `free` with attributes that a
    # second declaration would have to repeat.
    free(_ptr(p))


def _pool() -> Int:
    """The pool's address (0 if the runtime could not make it)."""
    var g = _get_global["molina.parallel.pool.2", _new_pool, _stop_pool]()
    return Int(g.value()) if g else 0


@always_inline
def _at[T: AnyType](addr: Int) -> Pointer[T, MutAnyOrigin]:
    return OpaquePointer[MutAnyOrigin](unsafe_from_address=addr).unsafe_bitcast[
        T
    ]()


@always_inline
def _ptr(addr: Int) -> OpaquePointer[MutUnsafeUntrackedOrigin]:
    """`addr` as C's `void *`.

    Mojo accepts one signature per C function in a program, so the calls here
    pass pointers, as the C headers and other Mojo libraries do: with an `Int`,
    a program that also uses such a library does not build.
    """
    return OpaquePointer[MutUnsafeUntrackedOrigin](unsafe_from_address=addr)


def _idle(p: Int, seen: UInt64) -> Bool:
    """Whether a worker that has seen loop `seen` has nothing to do: no
    later loop has started, and the pool is not stopping."""
    return (
        Atomic[UInt64].load(_at[UInt64](p + _ticket)) >> 32 == seen
        and Atomic[Int].load(_at[Int](p + _stop)) == 0
    )


def _sleep(p: Int, seen: UInt64):
    """Sleep until there is a loop later than `seen`, or the pool stops.

    A worker counts itself in `_sleepers` before it looks at the ticket for
    the last time, and a caller changes the ticket before it reads
    `_sleepers`, so one of the two sees the other. The mutex, held from that
    look until the wait begins, keeps the caller's signal from falling
    between them.
    """
    var sleepers = _at[Int](p + _sleepers)
    _ = external_call["pthread_mutex_lock", Int32](_ptr(p + _mutex))
    _ = Atomic[Int].fetch_add(sleepers, 1)
    while _idle(p, seen):
        _ = external_call["pthread_cond_wait", Int32](
            _ptr(p + _wakeup), _ptr(p + _mutex)
        )
    _ = Atomic[Int].fetch_add(sleepers, -1)
    _ = external_call["pthread_mutex_unlock", Int32](_ptr(p + _mutex))


def _wake_workers(p: Int):
    """Wake every sleeping worker, after a change that ends `_idle`."""
    _ = external_call["pthread_mutex_lock", Int32](_ptr(p + _mutex))
    _ = external_call["pthread_mutex_unlock", Int32](_ptr(p + _mutex))
    _ = external_call["pthread_cond_broadcast", Int32](_ptr(p + _wakeup))


def _claim_and_run(p: Int, gen: UInt64):
    """Run chunks of loop `gen` until none is left unclaimed (or a later
    loop has started)."""
    var t = _at[UInt64](p + _ticket)
    while True:
        var cur = Atomic[UInt64].load(t)
        if cur >> 32 != gen:
            return
        var entry = Atomic[Int].load(_at[Int](p + _entry))
        var ctx = Atomic[Int].load(_at[Int](p + _ctx))
        var c = Int(cur & 0xFFFFFFFF)
        if c >= Atomic[Int].load(_at[Int](p + _chunks)):
            return
        if Atomic[UInt64].compare_exchange(t, cur, cur + 1):
            Pointer(to=entry).unsafe_bitcast[_Entry]()[](ctx, c)
            _ = Atomic[Int].fetch_add(_at[Int](p + _done), 1)


def _worker(p: Int) abi("C") -> Int:
    """A worker thread: wait for a loop (polling, then asleep), claim its
    chunks, repeat; return once the pool stops."""
    var seen = UInt64.max  # no generation: join the loop that started us
    while True:
        var start = perf_counter_ns()
        while _idle(p, seen):
            if perf_counter_ns() - start >= _spin_ns:
                _sleep(p, seen)
            _ = external_call["sched_yield", Int32]()
        if Atomic[Int].load(_at[Int](p + _stop)) != 0:
            return 0
        seen = Atomic[UInt64].load(_at[UInt64](p + _ticket)) >> 32
        _claim_and_run(p, seen)


def _start_workers(p: Int, wanted: Int):
    """Start workers until there are `wanted`, or no more can be started."""
    # room for a `pthread_attr_t`: 56 bytes on Linux, 64 on macOS
    var storage = Array[UInt64, 16](fill=0)
    var attr = _ptr(Int(Pointer(to=storage)))
    _ = external_call["pthread_attr_init", Int32](attr)
    _ = external_call["pthread_attr_setstacksize", Int32](attr, _stack_bytes)
    var workers = _at[Int](p + _workers)
    while workers[] < wanted:
        var entry = _worker
        if (
            external_call["pthread_create", Int32](
                _at[UInt64](p + _tids + 8 * workers[]),
                Optional(attr),
                entry,
                _ptr(p),
            )
            != 0
        ):
            break
        workers[] += 1
    _ = external_call["pthread_attr_destroy", Int32](attr)
    _ = storage^


@fieldwise_init
struct _Loop(Movable):
    """What `_run_chunk` needs: the body's address, `n`, the chunks."""

    var body: Int
    var n: Int
    var chunks: Int


def _run_chunk[F: def(Int, Int, Int) -> None](ctx: Int, c: Int):
    """Chunk `c` of the loop whose `_Loop` is at `ctx`."""
    var loop = _at[_Loop](ctx)
    var n = loop[].n
    var k = loop[].chunks
    _at[F](loop[].body)[](c, n * c // k, n * (c + 1) // k)


def _run_chunks[F: def(Int, Int, Int) -> None](n: Int, chunks: Int, body: F):
    """Run `body(c, lo, hi)` for each of `chunks` (2 or more) chunks of
    `0..n` on the pool, the calling thread included."""
    var p = _pool()
    var idle = 0
    if p == 0 or not Atomic[Int].compare_exchange(_at[Int](p + _busy), idle, 1):
        for c in range(chunks):
            body(c, n * c // chunks, n * (c + 1) // chunks)
        return
    if _at[Int](p + _workers)[] < min(chunks, num_logical_cores()) - 1:
        _start_workers(p, min(chunks, num_logical_cores()) - 1)
    # Close the last loop to stragglers before rewriting its fields: a
    # claim needs the ticket unchanged since it read them. The fields are
    # atomic so that whoever reads a new one also sees the closed ticket;
    # plain writes could become visible before it on ARM.
    var t = _at[UInt64](p + _ticket)
    var gen = Atomic[UInt64].load(t) >> 32
    Atomic[UInt64].store(t, (gen << 32) | 0xFFFFFFFF)
    gen = (gen + 1) & 0xFFFFFFFF
    var loop = _Loop(Int(Pointer(to=body)), n, chunks)
    var entry: _Entry = _run_chunk[F]
    Atomic[Int].store(
        _at[Int](p + _entry), Pointer(to=entry).unsafe_bitcast[Int]()[]
    )
    Atomic[Int].store(_at[Int](p + _ctx), Int(Pointer(to=loop)))
    Atomic[Int].store(_at[Int](p + _chunks), chunks)
    var done = _at[Int](p + _done)
    Atomic[Int].store(done, 0)
    Atomic[UInt64].store(t, gen << 32)
    if Atomic[Int].load(_at[Int](p + _sleepers)) > 0:
        _wake_workers(p)
    _claim_and_run(p, gen)
    var spins = 0
    while Atomic[Int].load(done) < chunks:
        spins += 1
        if spins % 64 == 0:
            _ = external_call["sched_yield", Int32]()
    _ = loop^
    Atomic[Int].store(_at[Int](p + _busy), 0)
