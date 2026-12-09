#pragma once

#include <sycl/sycl.hpp>

struct KeyValue
{
  uint32_t key;
  uint32_t value;
};

const uint32_t kHashTableCapacity = 64*1024*1024; //128 * 1024 * 1024;

const uint32_t kNumKeyValues = kHashTableCapacity / 2;

// linear probing terminates only if the table always has an empty slot,
// and the slot index wraps around with & (kHashTableCapacity - 1)
static_assert(kNumKeyValues < kHashTableCapacity, "the hash table must never be full");
static_assert((kHashTableCapacity & (kHashTableCapacity - 1)) == 0, "the capacity must be a power of two");

const uint32_t kEmpty = 0xffffffff;

double insert_hashtable(sycl::queue &q,
                        KeyValue *pHashTable,
                        KeyValue *kvs,
                        uint32_t num_kvs);

double delete_hashtable(sycl::queue &q,
                        KeyValue *pHashTable,
                        KeyValue *kvs,
                        uint32_t num_kvs);

std::vector<KeyValue> iterate_hashtable(sycl::queue &q, KeyValue *pHashTable);
