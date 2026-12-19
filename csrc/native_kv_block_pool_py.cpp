// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// CPython bindings for the P2 prototype NativeBlockPool.
//
// Built as a SEPARATE extension module (vllm/native_kv_block_pool_C.abi3.so,
// PyInit_native_kv_block_pool_C) with the Python stable ABI (3.11), mirroring
// csrc/native_kv_cache_py.cpp.  It does not link torch and does not touch the
// production fs_io_C target, so running experiment servers keep their Python
// BlockPool untouched.

#include <Python.h>

#include "native_kv_block_pool.h"

#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using vllm_native_kv::NativeBlockInfo;
using vllm_native_kv::NativeBlockPool;
using vllm_native_kv::OutboxKind;
using vllm_native_kv::OutboxRecord;

struct PoolObject {
  PyObject_HEAD
  NativeBlockPool* pool;
};

inline void dict_set(PyObject* dict, const char* key, PyObject* value) {
  if (value != nullptr) {
    PyDict_SetItemString(dict, key, value);
    Py_DECREF(value);
  }
}

inline void dict_set_int(PyObject* dict, const char* key, long long value) {
  dict_set(dict, key, PyLong_FromLongLong(value));
}

inline void dict_set_bool(PyObject* dict, const char* key, bool value) {
  dict_set(dict, key, PyBool_FromLong(value ? 1 : 0));
}

inline void dict_set_str(PyObject* dict, const char* key, const char* value) {
  dict_set(dict, key, PyUnicode_FromString(value));
}

inline void dict_set_bytes(PyObject* dict, const char* key,
                           const std::string& value) {
  dict_set(dict, key,
           PyBytes_FromStringAndSize(value.data(),
                                     static_cast<Py_ssize_t>(value.size())));
}

PyObject* int_list_to_py(const std::vector<int32_t>& values) {
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(values.size()));
  if (list == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < values.size(); ++i) {
    PyObject* item = PyLong_FromLong(values[i]);
    if (item == nullptr || PyList_SetItem(list, static_cast<Py_ssize_t>(i),
                                          item) != 0) {
      Py_XDECREF(item);
      Py_DECREF(list);
      return nullptr;
    }
  }
  return list;
}

bool parse_int_list(PyObject* obj, std::vector<int32_t>& out,
                    const char* what) {
  PyObject* seq = PySequence_Fast(obj, what);
  if (seq == nullptr) {
    return false;
  }
  const Py_ssize_t n = PySequence_Size(seq);
  out.clear();
  out.reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PySequence_GetItem(seq, i);
    if (item == nullptr) {
      Py_DECREF(seq);
      return false;
    }
    PyObject* index = PyNumber_Index(item);
    Py_DECREF(item);
    if (index == nullptr) {
      Py_DECREF(seq);
      return false;
    }
    const long long value = PyLong_AsLongLong(index);
    Py_DECREF(index);
    if (value == -1 && PyErr_Occurred() != nullptr) {
      Py_DECREF(seq);
      return false;
    }
    if (value < std::numeric_limits<int32_t>::min() ||
        value > std::numeric_limits<int32_t>::max()) {
      PyErr_SetString(PyExc_OverflowError, "integer out of int32 range");
      Py_DECREF(seq);
      return false;
    }
    out.push_back(static_cast<int32_t>(value));
  }
  Py_DECREF(seq);
  return true;
}

bool parse_bytes(PyObject* obj, std::string& out, const char* what) {
  Py_buffer view;
  if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) != 0) {
    PyErr_SetString(PyExc_TypeError, what);
    return false;
  }
  out.assign(static_cast<const char*>(view.buf), static_cast<size_t>(view.len));
  PyBuffer_Release(&view);
  return true;
}

bool parse_bytes_list(PyObject* obj, std::vector<std::string>& out,
                      const char* what) {
  PyObject* seq = PySequence_Fast(obj, what);
  if (seq == nullptr) {
    return false;
  }
  const Py_ssize_t n = PySequence_Size(seq);
  out.clear();
  out.reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PySequence_GetItem(seq, i);
    if (item == nullptr) {
      Py_DECREF(seq);
      return false;
    }
    Py_buffer view;
    if (PyObject_GetBuffer(item, &view, PyBUF_SIMPLE) != 0) {
      Py_DECREF(item);
      Py_DECREF(seq);
      return false;
    }
    out.emplace_back(static_cast<const char*>(view.buf),
                     static_cast<size_t>(view.len));
    PyBuffer_Release(&view);
    Py_DECREF(item);
  }
  Py_DECREF(seq);
  return true;
}

const char* outbox_kind_name(OutboxKind kind) {
  switch (kind) {
    case OutboxKind::kAllocated:
      return "allocated";
    case OutboxKind::kEvicted:
      return "evicted";
    case OutboxKind::kAccessed:
      return "accessed";
    case OutboxKind::kHashRemoved:
      return "hash_removed";
    case OutboxKind::kHashStored:
      return "hash_stored";
    case OutboxKind::kAllBlocksCleared:
      return "all_blocks_cleared";
  }
  return "unknown";
}

PyObject* outbox_record_to_py(const OutboxRecord& rec) {
  PyObject* d = PyDict_New();
  if (d == nullptr) {
    return nullptr;
  }
  dict_set_str(d, "kind", outbox_kind_name(rec.kind));
  switch (rec.kind) {
    case OutboxKind::kAllocated:
    case OutboxKind::kEvicted:
    case OutboxKind::kAccessed:
      dict_set_int(d, "block_id", rec.block_id);
      break;
    case OutboxKind::kHashRemoved:
      dict_set_int(d, "block_id", rec.block_id);
      dict_set_bytes(d, "hash", rec.hash);
      dict_set_int(d, "group_idx", rec.group_idx);
      break;
    case OutboxKind::kHashStored:
      dict_set_int(d, "block_id", rec.block_id);
      dict_set_bytes(d, "hash", rec.hash);
      if (rec.has_parent) {
        dict_set_bytes(d, "parent_hash", rec.parent_hash);
      } else {
        dict_set(d, "parent_hash", Py_NewRef(Py_None));
      }
      dict_set_int(d, "group_idx", rec.group_idx);
      dict_set_int(d, "block_size", rec.block_size);
      dict_set_int(d, "num_hash_tokens", rec.num_hash_tokens);
      dict_set_int(d, "batch_id", rec.batch_id);
      dict_set_int(d, "batch_index", rec.batch_index);
      dict_set_int(d, "batch_size", rec.batch_size);
      break;
    case OutboxKind::kAllBlocksCleared:
      break;
  }
  return d;
}

int pool_init(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {
      "num_blocks",       "block_size",       "hash_block_size",
      "enable_caching",   "enable_kv_cache_events",
      "num_hash_lookahead_tokens", "medium", nullptr};
  int num_blocks = 0;
  int block_size = 0;
  int hash_block_size = 0;
  int enable_caching = 0;
  int enable_kv_cache_events = 0;
  int num_hash_lookahead_tokens = 0;
  const char* medium = nullptr;
  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "iiippis", const_cast<char**>(kwlist), &num_blocks,
          &block_size, &hash_block_size, &enable_caching,
          &enable_kv_cache_events, &num_hash_lookahead_tokens, &medium)) {
    return -1;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  if (obj->pool != nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "NativeBlockPool is already initialized");
    return -1;
  }
  NativeBlockPool* created = nullptr;
  try {
    created = new NativeBlockPool(
        static_cast<int32_t>(num_blocks), static_cast<int32_t>(block_size),
        static_cast<int32_t>(hash_block_size), enable_caching != 0,
        enable_kv_cache_events != 0,
        static_cast<int32_t>(num_hash_lookahead_tokens),
        medium == nullptr ? std::string("GPU") : std::string(medium));
  } catch (const std::invalid_argument& exc) {
    PyErr_SetString(PyExc_ValueError, exc.what());
    return -1;
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return -1;
  }
  obj->pool = created;
  return 0;
}

void pool_dealloc(PyObject* self) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  if (obj->pool != nullptr) {
    delete obj->pool;
    obj->pool = nullptr;
  }
  PyObject_Free(self);
}

// ---- getters ----

enum ConfigField {
  kNumBlocks = 0,
  kBlockSize,
  kHashBlockSize,
  kEnableCaching,
  kEnableKvCacheEvents,
  kNumHashLookaheadTokens,
  kMedium,
  kGroupIdx,
};

PyObject* pool_get_config(PyObject* self, void* closure) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  const NativeBlockPool* pool = obj->pool;
  if (pool == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "NativeBlockPool is not initialized");
    return nullptr;
  }
  switch (reinterpret_cast<intptr_t>(closure)) {
    case kNumBlocks:
      return PyLong_FromLong(pool->num_blocks());
    case kBlockSize:
      return PyLong_FromLong(pool->block_size());
    case kHashBlockSize:
      return PyLong_FromLong(pool->hash_block_size());
    case kEnableCaching:
      return PyBool_FromLong(pool->enable_caching() ? 1 : 0);
    case kEnableKvCacheEvents:
      return PyBool_FromLong(pool->enable_kv_cache_events() ? 1 : 0);
    case kNumHashLookaheadTokens:
      return PyLong_FromLong(pool->num_hash_lookahead_tokens());
    case kMedium:
      return PyUnicode_FromString(pool->medium().c_str());
    case kGroupIdx:
      return PyLong_FromLong(pool->group_idx());
    default:
      PyErr_SetString(PyExc_RuntimeError, "unknown config field");
      return nullptr;
  }
}

PyObject* pool_get_num_free_blocks(PyObject* self, PyObject* /*unused*/) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  return PyLong_FromLong(obj->pool->get_num_free_blocks());
}

PyObject* pool_get_usage(PyObject* self, PyObject* /*unused*/) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  return PyFloat_FromDouble(obj->pool->get_usage());
}

PyObject* pool_get_new_blocks(PyObject* self, PyObject* args,
                              PyObject* kwds) {
  static const char* kwlist[] = {"n", nullptr};
  int n = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "i",
                                   const_cast<char**>(kwlist), &n)) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    return int_list_to_py(obj->pool->get_new_blocks(n));
  } catch (const std::invalid_argument& exc) {
    PyErr_SetString(PyExc_ValueError, exc.what());
    return nullptr;
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
}

PyObject* pool_cache_full_blocks(PyObject* self, PyObject* args,
                                 PyObject* kwds) {
  static const char* kwlist[] = {"block_ids",        "hashes",
                                 "num_cached_blocks", "num_full_blocks",
                                 "block_size",       "group_idx",
                                 "materialized",     nullptr};
  PyObject* block_ids_obj = nullptr;
  PyObject* hashes_obj = nullptr;
  int num_cached_blocks = 0;
  int num_full_blocks = 0;
  int block_size = 0;
  int group_idx = 0;
  int materialized = 0;
  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "OOiiii|p", const_cast<char**>(kwlist), &block_ids_obj,
          &hashes_obj, &num_cached_blocks, &num_full_blocks, &block_size,
          &group_idx, &materialized)) {
    return nullptr;
  }
  std::vector<int32_t> block_ids;
  std::vector<std::string> hashes;
  if (!parse_int_list(block_ids_obj, block_ids,
                      "block_ids must be a sequence of integers") ||
      !parse_bytes_list(hashes_obj, hashes,
                        "hashes must be a sequence of bytes-like objects")) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    obj->pool->cache_full_blocks(block_ids, hashes, num_cached_blocks,
                                 num_full_blocks, block_size, group_idx,
                                 materialized != 0);
  } catch (const std::invalid_argument& exc) {
    PyErr_SetString(PyExc_ValueError, exc.what());
    return nullptr;
  } catch (const std::out_of_range& exc) {
    PyErr_SetString(PyExc_IndexError, exc.what());
    return nullptr;
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* pool_get_cached_block(PyObject* self, PyObject* args,
                                PyObject* kwds) {
  static const char* kwlist[] = {"hash", nullptr};
  PyObject* hash_obj = nullptr;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O",
                                   const_cast<char**>(kwlist), &hash_obj)) {
    return nullptr;
  }
  std::string hash;
  if (!parse_bytes(hash_obj, hash, "hash must be a bytes-like object")) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    const int32_t id = obj->pool->get_cached_block(hash);
    if (id < 0) {
      Py_RETURN_NONE;
    }
    return PyLong_FromLong(id);
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
}

PyObject* pool_lookup_prefix(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {"hashes", nullptr};
  PyObject* hashes_obj = nullptr;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O",
                                   const_cast<char**>(kwlist), &hashes_obj)) {
    return nullptr;
  }
  std::vector<std::string> hashes;
  if (!parse_bytes_list(hashes_obj, hashes,
                        "hashes must be a sequence of bytes-like objects")) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    return int_list_to_py(obj->pool->lookup_prefix(hashes));
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
}

PyObject* pool_touch(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {"block_ids", nullptr};
  PyObject* ids_obj = nullptr;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O",
                                   const_cast<char**>(kwlist), &ids_obj)) {
    return nullptr;
  }
  std::vector<int32_t> ids;
  if (!parse_int_list(ids_obj, ids,
                      "block_ids must be a sequence of integers")) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    obj->pool->touch(ids);
  } catch (const std::out_of_range& exc) {
    PyErr_SetString(PyExc_IndexError, exc.what());
    return nullptr;
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* pool_free_blocks(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {"ordered_block_ids", "evict_first", nullptr};
  PyObject* ids_obj = nullptr;
  int evict_first = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|p",
                                   const_cast<char**>(kwlist), &ids_obj,
                                   &evict_first)) {
    return nullptr;
  }
  std::vector<int32_t> ids;
  if (!parse_int_list(ids_obj, ids,
                      "ordered_block_ids must be a sequence of integers")) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    obj->pool->free_blocks(ids, evict_first != 0);
  } catch (const std::out_of_range& exc) {
    PyErr_SetString(PyExc_IndexError, exc.what());
    return nullptr;
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* pool_evict_blocks(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {"block_ids", nullptr};
  PyObject* ids_obj = nullptr;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O",
                                   const_cast<char**>(kwlist), &ids_obj)) {
    return nullptr;
  }
  std::vector<int32_t> ids;
  if (!parse_int_list(ids_obj, ids,
                      "block_ids must be a sequence of integers")) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    obj->pool->evict_blocks(ids);
  } catch (const std::out_of_range& exc) {
    PyErr_SetString(PyExc_IndexError, exc.what());
    return nullptr;
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* pool_new_step_starts(PyObject* self, PyObject* /*unused*/) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    obj->pool->new_step_starts();
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* pool_reset_prefix_cache(PyObject* self, PyObject* /*unused*/) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    return PyBool_FromLong(obj->pool->reset_prefix_cache() ? 1 : 0);
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
}

PyObject* pool_take_outbox(PyObject* self, PyObject* /*unused*/) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  std::vector<OutboxRecord> records;
  try {
    records = obj->pool->take_outbox();
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(records.size()));
  if (list == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < records.size(); ++i) {
    PyObject* item = outbox_record_to_py(records[i]);
    if (item == nullptr ||
        PyList_SetItem(list, static_cast<Py_ssize_t>(i), item) != 0) {
      Py_XDECREF(item);
      Py_DECREF(list);
      return nullptr;
    }
  }
  return list;
}

PyObject* pool_get_num_uncached_free_blocks(PyObject* self, PyObject* args,
                                            PyObject* kwds) {
  static const char* kwlist[] = {"limit", nullptr};
  int limit = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "i",
                                   const_cast<char**>(kwlist), &limit)) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  return PyLong_FromLong(obj->pool->get_num_uncached_free_blocks(limit));
}

PyObject* pool_free_order(PyObject* self, PyObject* /*unused*/) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  return int_list_to_py(obj->pool->free_order());
}

PyObject* pool_refs(PyObject* self, PyObject* /*unused*/) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  const auto refs = obj->pool->refs();
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(refs.size()));
  if (list == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < refs.size(); ++i) {
    PyObject* item =
        Py_BuildValue("[ii]", refs[i].first, refs[i].second);
    if (item == nullptr ||
        PyList_SetItem(list, static_cast<Py_ssize_t>(i), item) != 0) {
      Py_XDECREF(item);
      Py_DECREF(list);
      return nullptr;
    }
  }
  return list;
}

PyObject* pool_hash_index(PyObject* self, PyObject* /*unused*/) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  const auto index = obj->pool->hash_index();
  PyObject* d = PyDict_New();
  if (d == nullptr) {
    return nullptr;
  }
  for (const auto& entry : index) {
    PyObject* ids = int_list_to_py(entry.second);
    PyObject* key = PyBytes_FromStringAndSize(
        entry.first.data(), static_cast<Py_ssize_t>(entry.first.size()));
    if (ids == nullptr || key == nullptr ||
        PyDict_SetItem(d, key, ids) != 0) {
      Py_XDECREF(ids);
      Py_XDECREF(key);
      Py_DECREF(d);
      return nullptr;
    }
    Py_DECREF(ids);
    Py_DECREF(key);
  }
  return d;
}

PyObject* pool_unmaterialized_ids(PyObject* self, PyObject* /*unused*/) {
  auto* obj = reinterpret_cast<PoolObject*>(self);
  return int_list_to_py(obj->pool->unmaterialized_ids());
}

PyObject* pool_ref_count(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {"block_id", nullptr};
  int block_id = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "i",
                                   const_cast<char**>(kwlist), &block_id)) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    return PyLong_FromLong(obj->pool->ref_count(block_id));
  } catch (const std::out_of_range& exc) {
    PyErr_SetString(PyExc_IndexError, exc.what());
    return nullptr;
  }
}

PyObject* pool_is_block_unmaterialized(PyObject* self, PyObject* args,
                                       PyObject* kwds) {
  static const char* kwlist[] = {"block_id", nullptr};
  int block_id = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "i",
                                   const_cast<char**>(kwlist), &block_id)) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    return PyBool_FromLong(
        obj->pool->is_block_unmaterialized(block_id) ? 1 : 0);
  } catch (const std::out_of_range& exc) {
    PyErr_SetString(PyExc_IndexError, exc.what());
    return nullptr;
  }
}

PyObject* pool_is_block_writable(PyObject* self, PyObject* args,
                                 PyObject* kwds) {
  static const char* kwlist[] = {"block_id", nullptr};
  int block_id = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "i",
                                   const_cast<char**>(kwlist), &block_id)) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  try {
    return PyBool_FromLong(obj->pool->is_block_writable(block_id) ? 1 : 0);
  } catch (const std::out_of_range& exc) {
    PyErr_SetString(PyExc_IndexError, exc.what());
    return nullptr;
  }
}

PyObject* pool_block_info(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {"block_id", nullptr};
  int block_id = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "i",
                                   const_cast<char**>(kwlist), &block_id)) {
    return nullptr;
  }
  auto* obj = reinterpret_cast<PoolObject*>(self);
  NativeBlockInfo info;
  try {
    info = obj->pool->block_info(block_id);
  } catch (const std::out_of_range& exc) {
    PyErr_SetString(PyExc_IndexError, exc.what());
    return nullptr;
  }
  PyObject* d = PyDict_New();
  if (d == nullptr) {
    return nullptr;
  }
  dict_set_int(d, "block_id", info.block_id);
  dict_set_int(d, "ref_cnt", info.ref_cnt);
  dict_set_bool(d, "is_null", info.is_null);
  dict_set_bool(d, "in_free_queue", info.in_free_queue);
  dict_set_bool(d, "has_hash", info.has_hash);
  dict_set_bytes(d, "hash", info.hash);
  dict_set_int(d, "hash_num_tokens", info.hash_num_tokens);
  dict_set_bool(d, "unmaterialized", info.unmaterialized);
  dict_set_bool(d, "writable", info.writable);
  return d;
}

PyMethodDef pool_methods[] = {
    {"get_new_blocks", reinterpret_cast<PyCFunction>(pool_get_new_blocks),
     METH_VARARGS | METH_KEYWORDS,
     "get_new_blocks(n) -> list[int]\n\n"
     "Pop n blocks from the free-queue head (evicting cached hashes first)."},
    {"cache_full_blocks",
     reinterpret_cast<PyCFunction>(pool_cache_full_blocks),
     METH_VARARGS | METH_KEYWORDS,
     "cache_full_blocks(block_ids, hashes, num_cached_blocks, "
     "num_full_blocks, block_size, group_idx, materialized=False) -> None"},
    {"get_cached_block", reinterpret_cast<PyCFunction>(pool_get_cached_block),
     METH_VARARGS | METH_KEYWORDS,
     "get_cached_block(hash) -> int | None\n\nPrimary block id for a hash."},
    {"lookup_prefix", reinterpret_cast<PyCFunction>(pool_lookup_prefix),
     METH_VARARGS | METH_KEYWORDS,
     "lookup_prefix(hashes) -> list[int]\n\nPrimary ids of the longest cached "
     "prefix; stops at the first miss."},
    {"touch", reinterpret_cast<PyCFunction>(pool_touch),
     METH_VARARGS | METH_KEYWORDS,
     "touch(block_ids) -> None\n\nIncrement ref counts; ref 0 -> 1 leaves the "
     "free queue."},
    {"free_blocks", reinterpret_cast<PyCFunction>(pool_free_blocks),
     METH_VARARGS | METH_KEYWORDS,
     "free_blocks(ordered_block_ids, evict_first=False) -> None"},
    {"evict_blocks", reinterpret_cast<PyCFunction>(pool_evict_blocks),
     METH_VARARGS | METH_KEYWORDS,
     "evict_blocks(block_ids) -> None\n\nRemove cached hashes in the given "
     "order without touching refs or the free queue."},
    {"new_step_starts", pool_new_step_starts, METH_NOARGS,
     "new_step_starts() -> None\n\nMark prior-step cached blocks materialized."},
    {"reset_prefix_cache", pool_reset_prefix_cache, METH_NOARGS,
     "reset_prefix_cache() -> bool\n\nFalse unless only null block is used."},
    {"take_outbox", pool_take_outbox, METH_NOARGS,
     "take_outbox() -> list[dict]\n\nDrain ordered state-transition records."},
    {"get_num_free_blocks", pool_get_num_free_blocks, METH_NOARGS,
     "get_num_free_blocks() -> int"},
    {"get_usage", pool_get_usage, METH_NOARGS, "get_usage() -> float"},
    {"get_num_uncached_free_blocks",
     reinterpret_cast<PyCFunction>(pool_get_num_uncached_free_blocks),
     METH_VARARGS | METH_KEYWORDS,
     "get_num_uncached_free_blocks(limit) -> int"},
    {"free_order", pool_free_order, METH_NOARGS,
     "free_order() -> list[int]\n\nFree-queue block ids head -> tail."},
    {"refs", pool_refs, METH_NOARGS,
     "refs() -> list[list[int]]\n\n[[block_id, ref_cnt], ...] for refs > 0."},
    {"hash_index", pool_hash_index, METH_NOARGS,
     "hash_index() -> dict[bytes, list[int]]\n\nPrimary then duplicates in "
     "insertion order."},
    {"unmaterialized_ids", pool_unmaterialized_ids, METH_NOARGS,
     "unmaterialized_ids() -> list[int]"},
    {"ref_count", reinterpret_cast<PyCFunction>(pool_ref_count),
     METH_VARARGS | METH_KEYWORDS, "ref_count(block_id) -> int"},
    {"is_block_unmaterialized",
     reinterpret_cast<PyCFunction>(pool_is_block_unmaterialized),
     METH_VARARGS | METH_KEYWORDS, "is_block_unmaterialized(block_id) -> bool"},
    {"is_block_writable",
     reinterpret_cast<PyCFunction>(pool_is_block_writable),
     METH_VARARGS | METH_KEYWORDS, "is_block_writable(block_id) -> bool"},
    {"block_info", reinterpret_cast<PyCFunction>(pool_block_info),
     METH_VARARGS | METH_KEYWORDS, "block_info(block_id) -> dict"},
    {nullptr, nullptr, 0, nullptr},
};

PyGetSetDef pool_getset[] = {
    {"num_blocks", pool_get_config, nullptr, "Total block count.",
     reinterpret_cast<void*>(kNumBlocks)},
    {"block_size", pool_get_config, nullptr, "Block size in tokens.",
     reinterpret_cast<void*>(kBlockSize)},
    {"hash_block_size", pool_get_config, nullptr, "Hash block size in tokens.",
     reinterpret_cast<void*>(kHashBlockSize)},
    {"enable_caching", pool_get_config, nullptr, "Prefix caching enabled.",
     reinterpret_cast<void*>(kEnableCaching)},
    {"enable_kv_cache_events", pool_get_config, nullptr,
     "KV cache events enabled.",
     reinterpret_cast<void*>(kEnableKvCacheEvents)},
    {"num_hash_lookahead_tokens", pool_get_config, nullptr,
     "Hash lookahead token count.",
     reinterpret_cast<void*>(kNumHashLookaheadTokens)},
    {"medium", pool_get_config, nullptr, "Event medium string.",
     reinterpret_cast<void*>(kMedium)},
    {"group_idx", pool_get_config, nullptr, "Only supported KV group id (0).",
     reinterpret_cast<void*>(kGroupIdx)},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyType_Slot pool_slots[] = {
    {Py_tp_new, reinterpret_cast<void*>(PyType_GenericNew)},
    {Py_tp_init, reinterpret_cast<void*>(pool_init)},
    {Py_tp_dealloc, reinterpret_cast<void*>(pool_dealloc)},
    {Py_tp_methods, reinterpret_cast<void*>(pool_methods)},
    {Py_tp_getset, reinterpret_cast<void*>(pool_getset)},
    {Py_tp_doc,
     const_cast<char*>(
         "NativeBlockPool(num_blocks, block_size, hash_block_size, "
         "enable_caching, enable_kv_cache_events, "
         "num_hash_lookahead_tokens=0, medium='GPU')\n\n"
         "C++ logical GPU block pool for the single-group Qwen3 "
         "FullAttention contract (P2 prototype, not wired into production).")},
    {0, nullptr},
};

PyType_Spec pool_spec = {
    "native_kv_block_pool_C.NativeBlockPool",
    sizeof(PoolObject),
    0,
    Py_TPFLAGS_DEFAULT,
    pool_slots,
};

PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "native_kv_block_pool_C",
    "C++ logical GPU block pool prototype (Task.md P2).",
    -1,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit_native_kv_block_pool_C(void) {
  PyObject* module = PyModule_Create(&module_def);
  if (module == nullptr) {
    return nullptr;
  }
  PyObject* type = PyType_FromSpec(&pool_spec);
  if (type == nullptr) {
    Py_DECREF(module);
    return nullptr;
  }
  if (PyModule_AddObjectRef(module, "NativeBlockPool", type) < 0) {
    Py_DECREF(type);
    Py_DECREF(module);
    return nullptr;
  }
  Py_DECREF(type);
  return module;
}
