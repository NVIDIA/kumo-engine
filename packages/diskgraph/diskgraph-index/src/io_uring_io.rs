// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Batched asynchronous `io_uring` + optional `O_DIRECT` reader with 4 KiB-aligned
//! reusable buffers and transparent `pread` fallback.

use anyhow::{bail, Result};
use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::cell::RefCell;
use std::fs::File;
use std::io::{self, ErrorKind};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};

pub const PAGE_ALIGN: usize = 4096;
pub const DEFAULT_IO_URING_QD: usize = 64;
pub const MIN_IO_URING_QD: usize = 8;
pub const MAX_IO_URING_QD: usize = 256;
const MAX_COALESCE_BYTES: usize = 64 * 1024;
const MIN_ARENA_BYTES: usize = 64 * 1024;

pub const FEATURE_IO_ENV: &str = "DISKGRAPH_FEATURE_IO";
pub const WALK_IO_ENV: &str = "DISKGRAPH_WALK_IO";
pub const IO_URING_QD_ENV: &str = "DISKGRAPH_IO_URING_QD";

#[cfg(unix)]
pub type RawIoFd = std::os::unix::io::RawFd;
#[cfg(not(unix))]
pub type RawIoFd = i32;

/// Read backend mode for shard `features.bin` or `edges.bin` payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoMode {
    #[default]
    Mmap,
    IoUring,
    DirectIoUring,
}

impl IoMode {
    pub fn parse(value: &str, var_name: &str) -> Result<Self> {
        match value.trim() {
            "" | "mmap" => Ok(Self::Mmap),
            "io_uring" => Ok(Self::IoUring),
            "direct_io_uring" => Ok(Self::DirectIoUring),
            other => bail!(
                "{var_name} must be mmap, io_uring, or direct_io_uring (got {other:?})"
            ),
        }
    }

    pub fn from_env(var_name: &str) -> Result<Self> {
        match std::env::var(var_name) {
            Ok(val) => Self::parse(&val, var_name),
            Err(std::env::VarError::NotPresent) => Ok(Self::Mmap),
            Err(_) => bail!("{var_name} contains invalid UTF-8"),
        }
    }
}

pub fn feature_io_mode() -> Result<IoMode> {
    IoMode::from_env(FEATURE_IO_ENV)
}

pub fn walk_io_mode() -> Result<IoMode> {
    IoMode::from_env(WALK_IO_ENV)
}

pub fn clamp_qd(qd: usize) -> usize {
    qd.clamp(MIN_IO_URING_QD, MAX_IO_URING_QD)
}

pub fn io_uring_qd() -> usize {
    std::env::var(IO_URING_QD_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(clamp_qd)
        .unwrap_or(DEFAULT_IO_URING_QD)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoConfig {
    pub feature_io: IoMode,
    pub walk_io: IoMode,
    pub qd: usize,
}

impl IoConfig {
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            feature_io: feature_io_mode()?,
            walk_io: walk_io_mode()?,
            qd: io_uring_qd(),
        })
    }

    pub fn mmap_default() -> Self {
        Self {
            feature_io: IoMode::Mmap,
            walk_io: IoMode::Mmap,
            qd: DEFAULT_IO_URING_QD,
        }
    }
}

/// File handle opened for `io_uring` or `O_DIRECT` + `io_uring` reads.
pub struct IoFile {
    file: File,
    direct: bool,
}

impl IoFile {
    pub fn open(path: &Path, mode: IoMode) -> Result<Option<Self>> {
        match mode {
            IoMode::Mmap => Ok(None),
            IoMode::IoUring => {
                let file = File::open(path)?;
                Ok(Some(Self {
                    file,
                    direct: false,
                }))
            }
            IoMode::DirectIoUring => {
                #[cfg(target_os = "linux")]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    match std::fs::OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(path)
                    {
                        Ok(file) => Ok(Some(Self { file, direct: true })),
                        Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
                            static WARNED: AtomicBool = AtomicBool::new(false);
                            if !WARNED.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    path = %path.display(),
                                    "O_DIRECT rejected by filesystem (EINVAL); falling back to buffered io_uring"
                                );
                            }
                            let file = File::open(path)?;
                            Ok(Some(Self {
                                file,
                                direct: false,
                            }))
                        }
                        Err(err) => Err(err.into()),
                    }
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let file = File::open(path)?;
                    Ok(Some(Self {
                        file,
                        direct: false,
                    }))
                }
            }
        }
    }

    #[inline]
    pub fn raw_fd(&self) -> RawIoFd {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            self.file.as_raw_fd()
        }
        #[cfg(not(unix))]
        {
            let _ = &self.file;
            -1
        }
    }

    #[inline]
    pub fn is_direct(&self) -> bool {
        self.direct
    }

    #[inline]
    pub fn file(&self) -> &File {
        &self.file
    }
}

/// Logical unaligned read request for [`IoUringBatchReader::read_batch`].
#[derive(Debug, Clone, Copy)]
pub struct ReadReq {
    pub fd: RawIoFd,
    pub offset: u64,
    pub len: usize,
    pub user_idx: usize,
}

#[derive(Debug, Clone, Copy)]
struct IoOp {
    fd: RawIoFd,
    io_off: u64,
    io_len: usize,
    min_required: usize,
    arena_off: usize,
}

struct AlignedArena {
    ptr: NonNull<u8>,
    cap: usize,
}

// Safety: `AlignedArena` uniquely owns its heap buffer and has no thread-affine state.
unsafe impl Send for AlignedArena {}
unsafe impl Sync for AlignedArena {}

impl AlignedArena {
    const fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            cap: 0,
        }
    }

    fn ensure_capacity(&mut self, needed: usize) -> io::Result<()> {
        if needed <= self.cap {
            return Ok(());
        }
        let target = needed
            .max(MIN_ARENA_BYTES)
            .checked_next_power_of_two()
            .unwrap_or(needed);
        let new_cap = (target + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1);
        let layout = Layout::from_size_align(new_cap, PAGE_ALIGN)
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "aligned layout overflow"))?;
        // Zero-initialize once on growth so every subslice is valid initialized memory.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(new_ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        if self.cap > 0 {
            let old_layout = unsafe { Layout::from_size_align_unchecked(self.cap, PAGE_ALIGN) };
            unsafe { dealloc(self.ptr.as_ptr(), old_layout) };
        }
        self.ptr = new_ptr;
        self.cap = new_cap;
        Ok(())
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= self.cap);
        if len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
        }
    }
}

impl Drop for AlignedArena {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = unsafe { Layout::from_size_align_unchecked(self.cap, PAGE_ALIGN) };
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

/// Borrowed view over exact unaligned payload slices indexed by `ReadReq::user_idx`.
pub struct BatchSlices<'a> {
    buf: &'a [u8],
    slots: &'a [(usize, usize)],
}

impl<'a> BatchSlices<'a> {
    #[inline]
    pub fn get(&self, user_idx: usize) -> &'a [u8] {
        let (start, len) = self.slots[user_idx];
        if len == 0 {
            &[]
        } else {
            &self.buf[start..start + len]
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

impl<'a> std::ops::Index<usize> for BatchSlices<'a> {
    type Output = [u8];

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        self.get(index)
    }
}

enum Backend {
    #[cfg(target_os = "linux")]
    Uring(Box<io_uring::IoUring>),
    Pread,
}

/// Reusable per-thread batched `io_uring` reader with 4 KiB-aligned page buffers.
pub struct IoUringBatchReader {
    backend: Backend,
    qd: usize,
    arena: AlignedArena,
    ops: Vec<IoOp>,
    slots: Vec<(usize, usize)>,
}

impl IoUringBatchReader {
    pub fn new(qd: usize) -> Self {
        let qd = clamp_qd(qd);
        let backend = Self::init_backend(qd);
        Self {
            backend,
            qd,
            arena: AlignedArena::new(),
            ops: Vec::with_capacity(qd * 2),
            slots: Vec::with_capacity(qd * 2),
        }
    }

    /// Construct a reader explicitly using the `pread` fallback path.
    pub fn new_pread_fallback(qd: usize) -> Self {
        let qd = clamp_qd(qd);
        Self {
            backend: Backend::Pread,
            qd,
            arena: AlignedArena::new(),
            ops: Vec::with_capacity(qd * 2),
            slots: Vec::with_capacity(qd * 2),
        }
    }

    fn init_backend(qd: usize) -> Backend {
        #[cfg(target_os = "linux")]
        {
            let ring_entries = (qd * 2).next_power_of_two() as u32;
            match io_uring::IoUring::new(ring_entries) {
                Ok(ring) => Backend::Uring(Box::new(ring)),
                Err(err) => {
                    static WARNED: AtomicBool = AtomicBool::new(false);
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        tracing::warn!(
                            error = %err,
                            raw_os_error = ?err.raw_os_error(),
                            "io_uring_setup unavailable; falling back to pread"
                        );
                    }
                    Backend::Pread
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = qd;
            Backend::Pread
        }
    }

    #[inline]
    pub fn is_uring_active(&self) -> bool {
        match &self.backend {
            #[cfg(target_os = "linux")]
            Backend::Uring(_) => true,
            Backend::Pread => false,
        }
    }

    #[inline]
    pub fn qd(&self) -> usize {
        self.qd
    }

    pub fn ensure_qd(&mut self, qd: usize) {
        let qd = clamp_qd(qd);
        if qd <= self.qd {
            return;
        }
        self.qd = qd;
        if self.is_uring_active() {
            self.backend = Self::init_backend(qd);
        }
    }

    /// Execute a batch of reads, aligning offsets/lengths to 4 KiB pages when `direct`
    /// is true (`O_DIRECT`), coalescing contiguous/same-page spans up to 64 KiB,
    /// handling EOF short reads cleanly, and returning exact unaligned slices indexed
    /// by `ReadReq::user_idx`.
    pub fn read_batch<'a>(
        &'a mut self,
        reqs: &[ReadReq],
        direct: bool,
    ) -> io::Result<BatchSlices<'a>> {
        self.ops.clear();
        if reqs.is_empty() {
            self.slots.clear();
            return Ok(BatchSlices {
                buf: &[],
                slots: &[],
            });
        }

        let max_user_idx = reqs.iter().map(|r| r.user_idx).max().unwrap_or(0);
        self.slots.clear();
        self.slots.resize(max_user_idx + 1, (0, 0));

        let mut arena_cursor = 0usize;
        for req in reqs {
            if req.len == 0 {
                self.slots[req.user_idx] = (0, 0);
                continue;
            }
            let (aligned_off, head_pad, aligned_len) = if direct {
                let aligned_off = req.offset & !(PAGE_ALIGN as u64 - 1);
                let head_pad = (req.offset - aligned_off) as usize;
                let raw_end = head_pad.checked_add(req.len).ok_or_else(|| {
                    io::Error::new(ErrorKind::InvalidInput, "read length overflow")
                })?;
                let aligned_len = (raw_end + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1);
                (aligned_off, head_pad, aligned_len)
            } else {
                (req.offset, 0usize, req.len)
            };
            let min_req = head_pad + req.len;

            if let Some(prev) = self.ops.last_mut() {
                let prev_end = prev.io_off + prev.io_len as u64;
                if prev.fd == req.fd && aligned_off >= prev.io_off && aligned_off <= prev_end {
                    let cand_end = prev_end.max(aligned_off + aligned_len as u64);
                    let cand_len = (cand_end - prev.io_off) as usize;
                    if cand_len <= MAX_COALESCE_BYTES {
                        let rel_off = (req.offset - prev.io_off) as usize;
                        prev.io_len = cand_len;
                        prev.min_required = prev.min_required.max(rel_off + req.len);
                        arena_cursor = prev.arena_off + cand_len;
                        self.slots[req.user_idx] = (prev.arena_off + rel_off, req.len);
                        continue;
                    }
                }
            }

            let arena_off = (arena_cursor + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1);
            arena_cursor = arena_off
                .checked_add(aligned_len)
                .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "arena offset overflow"))?;
            self.ops.push(IoOp {
                fd: req.fd,
                io_off: aligned_off,
                io_len: aligned_len,
                min_required: min_req,
                arena_off,
            });
            self.slots[req.user_idx] = (arena_off + head_pad, req.len);
        }

        if self.ops.is_empty() {
            return Ok(BatchSlices {
                buf: &[],
                slots: &self.slots,
            });
        }

        self.arena.ensure_capacity(arena_cursor)?;
        let arena_ptr = self.arena.as_mut_ptr();

        match &mut self.backend {
            #[cfg(target_os = "linux")]
            Backend::Uring(ring) => {
                submit_uring_ops(ring, &self.ops, self.qd, direct, arena_ptr)?;
            }
            Backend::Pread => {
                for op in &self.ops {
                    pread_op(op, direct, arena_ptr)?;
                }
            }
        }

        Ok(BatchSlices {
            buf: self.arena.as_slice(arena_cursor),
            slots: &self.slots,
        })
    }
}

#[cfg(target_os = "linux")]
fn submit_uring_ops(
    ring: &mut io_uring::IoUring,
    ops: &[IoOp],
    qd: usize,
    direct: bool,
    arena_ptr: *mut u8,
) -> io::Result<()> {
    use io_uring::{opcode, types};

    let total = ops.len();
    let mut next_submit = 0usize;
    let mut in_flight = 0usize;
    let mut completed = 0usize;
    let mut first_err: Option<io::Error> = None;

    while completed < total {
        if first_err.is_none() && next_submit < total && in_flight < qd {
            let to_push = (qd - in_flight).min(total - next_submit);
            let mut push_err: Option<io::Error> = None;
            {
                let mut sq = ring.submission();
                for (op_idx, op) in ops
                    .iter()
                    .enumerate()
                    .skip(next_submit)
                    .take(to_push)
                {
                    let len_u32 = match u32::try_from(op.io_len) {
                        Ok(v) => v,
                        Err(_) => {
                            push_err = Some(io::Error::new(
                                ErrorKind::InvalidInput,
                                "io_uring read exceeds u32::MAX",
                            ));
                            break;
                        }
                    };
                    let dst = unsafe { arena_ptr.add(op.arena_off) };
                    let sqe = opcode::Read::new(types::Fd(op.fd), dst, len_u32)
                        .offset(op.io_off)
                        .build()
                        .user_data(op_idx as u64);
                    if unsafe { sq.push(&sqe) }.is_err() {
                        push_err = Some(io::Error::new(
                            ErrorKind::Other,
                            "io_uring submission queue unexpectedly full",
                        ));
                        break;
                    }
                    next_submit += 1;
                    in_flight += 1;
                }
            }
            if let Some(err) = push_err {
                first_err = Some(err);
                if in_flight == 0 {
                    break;
                }
            }
        }

        if in_flight == 0 {
            break;
        }

        // When ops.len() <= qd, next_submit == total immediately, so this executes
        // a single submit_and_wait(ops.len()) syscall for the entire batch.
        let want = if first_err.is_some() || next_submit >= total {
            in_flight
        } else {
            (qd / 2).max(1).min(in_flight)
        };

        if let Err(err) = ring.submit_and_wait(want) {
            if err.raw_os_error() != Some(libc::EINTR) && first_err.is_none() {
                first_err = Some(err);
            }
        }

        let mut cq = ring.completion();
        for cqe in &mut cq {
            let op_idx = cqe.user_data() as usize;
            let res = cqe.result();
            in_flight -= 1;
            completed += 1;
            if first_err.is_none() {
                if let Err(err) = complete_uring_cqe(&ops[op_idx], direct, arena_ptr, res) {
                    first_err = Some(err);
                }
            }
        }
    }

    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[inline]
fn complete_uring_cqe(
    op: &IoOp,
    direct: bool,
    arena_ptr: *mut u8,
    cqe_res: i32,
) -> io::Result<()> {
    if cqe_res >= 0 && (cqe_res as usize) >= op.min_required {
        return Ok(());
    }
    if cqe_res == 0 {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "unexpected EOF in io_uring read",
        ));
    }
    if cqe_res > 0 {
        // Short read before min_required: complete remaining bytes via pread.
        return pread_op_from(op, direct, arena_ptr, cqe_res as usize);
    }
    let errno = -cqe_res;
    if errno == libc::EINTR || errno == libc::EAGAIN {
        return pread_op(op, direct, arena_ptr);
    }
    Err(io::Error::from_raw_os_error(errno))
}

fn pread_op(op: &IoOp, direct: bool, arena_ptr: *mut u8) -> io::Result<()> {
    pread_op_from(op, direct, arena_ptr, 0)
}

#[cfg(unix)]
fn pread_op_from(op: &IoOp, direct: bool, arena_ptr: *mut u8, already: usize) -> io::Result<()> {
    // Under O_DIRECT, file offset, buffer pointer, and transfer size must stay 4 KiB-aligned,
    // so if an earlier partial read was not page-aligned, re-issue from the aligned start.
    let mut done = if direct && (already & (PAGE_ALIGN - 1)) != 0 {
        0usize
    } else {
        already
    };
    while done < op.min_required {
        let dst = unsafe { arena_ptr.add(op.arena_off + done) };
        let rem = op.io_len - done;
        let off = (op.io_off + done as u64) as libc::off_t;
        let rc = unsafe { libc::pread(op.fd, dst as *mut libc::c_void, rem, off) };
        if rc > 0 {
            let n = rc as usize;
            done += n;
            if direct && done < op.min_required && (done & (PAGE_ALIGN - 1)) != 0 {
                // Non-page-multiple return on O_DIRECT only happens at physical EOF.
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF during O_DIRECT pread",
                ));
            }
        } else if rc == 0 {
            return Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                "unexpected EOF during pread",
            ));
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn pread_op_from(_op: &IoOp, _direct: bool, _arena_ptr: *mut u8, _already: usize) -> io::Result<()> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "raw fd pread is only supported on unix targets",
    ))
}

thread_local! {
    static THREAD_URING_READER: RefCell<Option<IoUringBatchReader>> = const { RefCell::new(None) };
}

/// Borrow this thread's reusable [`IoUringBatchReader`], initializing it lazily
/// with queue depth `qd`. Uses take-and-restore so nested calls cannot panic.
pub fn with_thread_uring_reader<R>(
    qd: usize,
    f: impl FnOnce(&mut IoUringBatchReader) -> Result<R>,
) -> Result<R> {
    let taken = THREAD_URING_READER.with(|cell| cell.borrow_mut().take());
    let mut reader = match taken {
        Some(mut r) => {
            r.ensure_qd(qd);
            r
        }
        None => IoUringBatchReader::new(qd),
    };
    let result = f(&mut reader);
    THREAD_URING_READER.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(reader);
        }
    });
    result
}

/// Advise the OS kernel to drop clean page-cache pages for `path` (`POSIX_FADV_DONTNEED`).
pub fn evict_file_cache(path: &Path) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let file = File::open(path)?;
        let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        Ok(())
    }
}

/// Query `(resident_pages, total_pages)` of `path` in the OS page cache via `mincore(2)`.
pub fn file_resident_pages(path: &Path) -> io::Result<(usize, usize)> {
    #[cfg(target_os = "linux")]
    {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Ok((0, 0));
        }
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }.max(4096);
        let total_pages = len.saturating_add(page_size - 1) / page_size;
        let mut vec = vec![0u8; total_pages];
        let rc = unsafe {
            libc::mincore(
                map.as_ptr() as *mut libc::c_void,
                len,
                vec.as_mut_ptr() as *mut libc::c_uchar,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
        Ok((resident, total_pages))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        Ok((0, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn io_mode_parsing_and_qd_clamping() {
        assert_eq!(IoMode::parse("", FEATURE_IO_ENV).unwrap(), IoMode::Mmap);
        assert_eq!(IoMode::parse("mmap", FEATURE_IO_ENV).unwrap(), IoMode::Mmap);
        assert_eq!(
            IoMode::parse(" io_uring ", FEATURE_IO_ENV).unwrap(),
            IoMode::IoUring
        );
        assert_eq!(
            IoMode::parse("direct_io_uring", WALK_IO_ENV).unwrap(),
            IoMode::DirectIoUring
        );
        assert!(IoMode::parse("aio", FEATURE_IO_ENV).is_err());

        assert_eq!(clamp_qd(0), 8);
        assert_eq!(clamp_qd(7), 8);
        assert_eq!(clamp_qd(8), 8);
        assert_eq!(clamp_qd(64), 64);
        assert_eq!(clamp_qd(256), 256);
        assert_eq!(clamp_qd(1024), 256);
    }

    #[cfg(unix)]
    #[test]
    fn batch_reader_unaligned_cross_4k_boundary_eof_tail_and_pread_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("payload.bin");
        // Non-page-multiple length (19,137 bytes = 4 * 4096 + 2753) to exercise O_DIRECT EOF short reads.
        let file_len = 19_137usize;
        let expected: Vec<u8> = (0..file_len)
            .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xFF) as u8)
            .collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&expected).unwrap();
            f.sync_all().unwrap();
        }

        // Cover: empty reads, unaligned small reads, same-page coalesced reads,
        // cross-4K-boundary reads, multi-page (>8 KiB) reads, exact EOF-tail reads,
        // duplicate spans with distinct user_idx, and >qd sliding-window batches.
        let mut raw_spans: Vec<(usize, usize)> = vec![
            (0, 0),
            (13, 79),
            (92, 141),
            (13, 79), // duplicate span
            (4077, 63), // crosses 4096 page boundary
            (8101, 9013), // crosses 8192, 12288, and 16384 boundaries
            (19_000, 137), // exact unaligned EOF tail
            (file_len, 0), // zero-len at EOF
        ];
        let mut state = 0x5A17_9E37_79B9_7F4Au64;
        for _ in 0..192 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let off = (state as usize) % (file_len - 1);
            let max_len = (file_len - off).min(5000);
            let len = ((state >> 16) as usize) % (max_len + 1);
            raw_spans.push((off, len));
        }

        for mode in [IoMode::IoUring, IoMode::DirectIoUring] {
            let io_file = IoFile::open(&path, mode).unwrap().unwrap();
            let fd = io_file.raw_fd();
            let direct = io_file.is_direct();

            // Permute user_idx vs sorted offset order.
            let mut reqs: Vec<ReadReq> = raw_spans
                .iter()
                .enumerate()
                .map(|(orig_idx, &(off, len))| ReadReq {
                    fd,
                    offset: off as u64,
                    len,
                    user_idx: raw_spans.len() - 1 - orig_idx,
                })
                .collect();
            reqs.sort_unstable_by_key(|r| (r.fd, r.offset));

            for mut reader in [
                IoUringBatchReader::new(16),
                IoUringBatchReader::new_pread_fallback(16),
            ] {
                let uring_active = reader.is_uring_active();
                let slices = reader.read_batch(&reqs, direct).unwrap();
                for (orig_idx, &(off, len)) in raw_spans.iter().enumerate() {
                    let uidx = raw_spans.len() - 1 - orig_idx;
                    assert_eq!(
                        slices.get(uidx),
                        &expected[off..off + len],
                        "mismatch for mode={mode:?} uring={uring_active} off={off} len={len}"
                    );
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn direct_io_uring_leaves_zero_pages_in_linux_page_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("features_direct.bin");
        let file_len = 65_536usize + 777;
        let expected: Vec<u8> = (0..file_len)
            .map(|i| ((i.wrapping_mul(73).wrapping_add(29)) & 0xFF) as u8)
            .collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&expected).unwrap();
            f.sync_all().unwrap();
        }
        evict_file_cache(&path).unwrap();
        let (res_before, total_pages) = file_resident_pages(&path).unwrap();
        assert!(total_pages >= 16);
        assert_eq!(res_before, 0, "expected cold file after POSIX_FADV_DONTNEED");

        let io_file = IoFile::open(&path, IoMode::DirectIoUring).unwrap().unwrap();
        if !io_file.is_direct() {
            // Filesystem (e.g. tmpfs) rejected O_DIRECT; skip residency assertion.
            return;
        }

        let spans: Vec<(usize, usize)> = (0..16)
            .map(|p| (p * 4096 + 37, 519))
            .chain(std::iter::once((65_536, 777)))
            .collect();
        let reqs: Vec<ReadReq> = spans
            .iter()
            .enumerate()
            .map(|(idx, &(off, len))| ReadReq {
                fd: io_file.raw_fd(),
                offset: off as u64,
                len,
                user_idx: idx,
            })
            .collect();

        let mut uring = IoUringBatchReader::new(32);
        let slices = uring.read_batch(&reqs, true).unwrap();
        for (idx, &(off, len)) in spans.iter().enumerate() {
            assert_eq!(slices.get(idx), &expected[off..off + len]);
        }

        let (res_after_direct, _) = file_resident_pages(&path).unwrap();
        assert_eq!(
            res_after_direct, 0,
            "O_DIRECT + io_uring must not populate Linux page cache"
        );
    }
}
