#pragma once

/*
 * Compatibility shim for older GCC cross toolchains that do not ship
 * C11 <stdatomic.h> headers (for example arm-linux-gnueabihf-gcc 4.8.x).
 *
 * The project only needs integer atomics with load/store/fetch_add/fence,
 * which map cleanly to GCC __atomic builtins.
 */

#ifndef __ATOMIC_RELAXED
#error "Compiler does not support GCC __atomic builtins required by this shim."
#endif

typedef int memory_order;

#define memory_order_relaxed __ATOMIC_RELAXED
#define memory_order_consume __ATOMIC_CONSUME
#define memory_order_acquire __ATOMIC_ACQUIRE
#define memory_order_release __ATOMIC_RELEASE
#define memory_order_acq_rel __ATOMIC_ACQ_REL
#define memory_order_seq_cst __ATOMIC_SEQ_CST

#ifndef _Atomic
#define _Atomic volatile
#endif

#define atomic_load_explicit(obj, order) __atomic_load_n((obj), (order))
#define atomic_store_explicit(obj, val, order) __atomic_store_n((obj), (val), (order))
#define atomic_fetch_add_explicit(obj, arg, order) __atomic_fetch_add((obj), (arg), (order))
#define atomic_thread_fence(order) __atomic_thread_fence((order))

#define atomic_load(obj) atomic_load_explicit((obj), memory_order_seq_cst)
#define atomic_store(obj, val) atomic_store_explicit((obj), (val), memory_order_seq_cst)
