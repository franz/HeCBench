// OpenCL C port of linearprobing-cuda/linearprobing.cu

typedef struct
{
  uint key;
  uint value;
} KeyValue;

// must match kHashTableCapacity in linearprobing.h
#define kHashTableCapacity (64u*1024u*1024u) //128 * 1024 * 1024;

#define kEmpty 0xffffffffu

// 32 bit Murmur3 hash
uint hash(uint k)
{
  k ^= k >> 16;
  k *= 0x85ebca6bu;
  k ^= k >> 13;
  k *= 0xc2b2ae35u;
  k ^= k >> 16;
  return k & (kHashTableCapacity-1);
}

// Insert the key/values in kvs into the hashtable
__kernel void
k_hashtable_insert(__global KeyValue*restrict hashtable,
                   __global const KeyValue*restrict kvs,
                   uint numkvs)
{
  uint tid = get_global_id(0);
  if (tid < numkvs)
  {
    uint key = kvs[tid].key;
    uint value = kvs[tid].value;
    uint slot = hash(key);

    while (true)
    {
      uint prev = atomic_cmpxchg(&hashtable[slot].key, kEmpty, key);
      if (prev == kEmpty || prev == key)
      {
        hashtable[slot].value = value;
        return;
      }

      slot = (slot + 1) & (kHashTableCapacity-1);
    }
  }
}

// Delete each key in kvs from the hash table, if the key exists
// A deleted key is left in the hash table, but its value is set to kEmpty
// Deleted keys are not reused; once a key is assigned a slot, it never moves
__kernel void
k_hashtable_delete(__global KeyValue*restrict hashtable,
                   __global const KeyValue*restrict kvs,
                   uint numkvs)
{
  uint tid = get_global_id(0);
  if (tid < numkvs)
  {
    uint key = kvs[tid].key;
    uint slot = hash(key);

    while (true)
    {
      if (hashtable[slot].key == key)
      {
        hashtable[slot].value = kEmpty;
        return;
      }
      if (hashtable[slot].key == kEmpty)
      {
        return;
      }
      slot = (slot + 1) & (kHashTableCapacity - 1);
    }
  }
}

// Iterate over every item in the hashtable; return non-empty key/values
__kernel void
k_iterate_hashtable(__global KeyValue*restrict pHashTable,
                    __global KeyValue*restrict kvs,
                    __global uint* kvs_size)
{
  uint tid = get_global_id(0);
  if (tid < kHashTableCapacity)
  {
    if (pHashTable[tid].key != kEmpty)
    {
      uint value = pHashTable[tid].value;
      if (value != kEmpty)
      {
        uint size = atomic_add(kvs_size, 1u);
        kvs[size] = pHashTable[tid];
      }
    }
  }
}
