//! Wait-free single-producer single-consumer (SPSC) bounded ring buffer for
//! real-time audio sample streaming and lock-free mixer commands.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Tagged stereo frame stored in streaming prefetch ring buffers.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct RingStereoFrame {
    pub left: f32,
    pub right: f32,
    pub epoch: u64,
}

#[repr(align(64))]
#[derive(Debug)]
struct CacheAligned<T>(T);

/// Internal storage for a bounded wait-free SPSC ring buffer.
#[derive(Debug)]
struct SpscRing<T> {
    head: CacheAligned<AtomicUsize>,
    tail: CacheAligned<AtomicUsize>,
    cap: usize,
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// SAFETY: SpscRing enforces single-producer / single-consumer access via SpscProducer / SpscConsumer.
// Elements written by the producer become visible to the consumer via Acquire/Release on `tail`,
// and slots are released back to the producer via Acquire/Release on `head`.
unsafe impl<T: Send> Send for SpscRing<T> {}
unsafe impl<T: Send> Sync for SpscRing<T> {}

impl<T> SpscRing<T> {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let slots_len = cap + 1;
        let mut vec = Vec::with_capacity(slots_len);
        for _ in 0..slots_len {
            vec.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            head: CacheAligned(AtomicUsize::new(0)),
            tail: CacheAligned(AtomicUsize::new(0)),
            cap,
            slots: vec.into_boxed_slice(),
        }
    }

    #[inline]
    fn slots_len(&self) -> usize {
        self.cap + 1
    }

    #[inline]
    fn next_idx(&self, idx: usize) -> usize {
        let next = idx + 1;
        if next == self.slots_len() { 0 } else { next }
    }

    #[inline]
    fn used_slots(&self, head: usize, tail: usize) -> usize {
        if tail >= head {
            tail - head
        } else {
            self.slots_len() - head + tail
        }
    }
}

impl<T> Drop for SpscRing<T> {
    fn drop(&mut self) {
        let mut head = *self.head.0.get_mut();
        let tail = *self.tail.0.get_mut();
        while head != tail {
            // SAFETY: Indices in [head, tail) were initialized by the producer and not yet consumed.
            unsafe {
                (*self.slots[head].get()).assume_init_drop();
            }
            head = self.next_idx(head);
        }
    }
}

/// Producer endpoint of a bounded wait-free SPSC ring buffer.
#[derive(Debug)]
pub struct SpscProducer<T> {
    ring: Arc<SpscRing<T>>,
}

/// Consumer endpoint of a bounded wait-free SPSC ring buffer.
#[derive(Debug)]
pub struct SpscConsumer<T> {
    ring: Arc<SpscRing<T>>,
}

/// Creates a bounded wait-free SPSC ring buffer pair with at least `capacity` usable slots.
pub fn spsc_channel<T: Send>(capacity: usize) -> (SpscProducer<T>, SpscConsumer<T>) {
    let ring = Arc::new(SpscRing::new(capacity));
    (
        SpscProducer {
            ring: Arc::clone(&ring),
        },
        SpscConsumer { ring },
    )
}

impl<T> SpscProducer<T> {
    /// Maximum number of items the ring buffer can hold simultaneously.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.ring.cap
    }

    /// Approximate number of free slots available for writing.
    #[inline]
    pub fn available_write(&self) -> usize {
        let tail = self.ring.tail.0.load(Ordering::Relaxed);
        let head = self.ring.head.0.load(Ordering::Acquire);
        self.ring.cap - self.ring.used_slots(head, tail)
    }

    /// Pushes one item without blocking. Returns `Err(item)` if the ring buffer is full.
    #[inline]
    pub fn push(&mut self, item: T) -> Result<(), T> {
        let tail = self.ring.tail.0.load(Ordering::Relaxed);
        let head = self.ring.head.0.load(Ordering::Acquire);
        let next_tail = self.ring.next_idx(tail);
        if next_tail == head {
            return Err(item);
        }
        // SAFETY: Only the producer writes to `slots[tail]`, and `next_tail != head` guarantees
        // this slot is not currently owned by the consumer.
        unsafe {
            (*self.ring.slots[tail].get()).write(item);
        }
        self.ring.tail.0.store(next_tail, Ordering::Release);
        Ok(())
    }

    /// Pushes as many `Copy` items as fit without blocking, returning the count written.
    pub fn push_slice(&mut self, items: &[T]) -> usize
    where
        T: Copy,
    {
        if items.is_empty() {
            return 0;
        }
        let mut tail = self.ring.tail.0.load(Ordering::Relaxed);
        let head = self.ring.head.0.load(Ordering::Acquire);
        let avail = self.ring.cap - self.ring.used_slots(head, tail);
        let count = items.len().min(avail);
        if count == 0 {
            return 0;
        }
        for &item in &items[..count] {
            // SAFETY: `count <= avail` ensures every slot written is free.
            unsafe {
                (*self.ring.slots[tail].get()).write(item);
            }
            tail = self.ring.next_idx(tail);
        }
        self.ring.tail.0.store(tail, Ordering::Release);
        count
    }
}

impl<T> SpscConsumer<T> {
    /// Maximum number of items the ring buffer can hold simultaneously.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.ring.cap
    }

    /// Approximate number of items currently available for reading.
    #[inline]
    pub fn available_read(&self) -> usize {
        let head = self.ring.head.0.load(Ordering::Relaxed);
        let tail = self.ring.tail.0.load(Ordering::Acquire);
        self.ring.used_slots(head, tail)
    }

    /// Pops the oldest item without blocking, or returns `None` if empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        let head = self.ring.head.0.load(Ordering::Relaxed);
        let tail = self.ring.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        // SAFETY: `head != tail` guarantees `slots[head]` was initialized by the producer
        // before the Release store to `tail`.
        let val = unsafe { (*self.ring.slots[head].get()).assume_init_read() };
        let next_head = self.ring.next_idx(head);
        self.ring.head.0.store(next_head, Ordering::Release);
        Some(val)
    }

    /// Peeks at the oldest item without consuming it.
    #[inline]
    pub fn peek(&self) -> Option<&T> {
        let head = self.ring.head.0.load(Ordering::Relaxed);
        let tail = self.ring.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        // SAFETY: `head != tail` guarantees `slots[head]` is initialized and only the consumer
        // can advance `head` (and `&self` prevents concurrent `pop`).
        Some(unsafe { (*self.ring.slots[head].get()).assume_init_ref() })
    }
}
