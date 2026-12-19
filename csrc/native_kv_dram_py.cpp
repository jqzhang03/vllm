// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// CPython bindings for the native DRAM primary-tier pool.  The extension is
// compiled into the existing `fs_io_C` target, so no new build entry is needed.

#include "native_kv_dram.h"

#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using vllm_native_kv::DramChunkInfo;
using vllm_native_kv::DramCompleteLoadResult;
using vllm_native_kv::DramCompleteStoreResult;
using vllm_native_kv::DramDemandInfo;
using vllm_native_kv::DramInvalidateResult;
using vllm_native_kv::DramLookupState;
using vllm_native_kv::DramPrepareStoreResult;
using vllm_native_kv::DramStats;
using vllm_native_kv::NativeDramPool;

struct DramObject {
  PyObject_HEAD
  NativeDramPool* pool;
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

inline void dict_set_uint(PyObject* dict, const char* key,
                          unsigned long long value) {
  dict_set(dict, key, PyLong_FromUnsignedLongLong(value));
}

inline void dict_set_double(PyObject* dict, const char* key, double value) {
  dict_set(dict, key, PyFloat_FromDouble(value));
}

inline void dict_set_bool(PyObject* dict, const char* key, bool value) {
  dict_set(dict, key, PyBool_FromLong(value ? 1 : 0));
}

PyObject* bytes_to_py(const std::string& value) {
  return PyBytes_FromStringAndSize(value.data(),
                                   static_cast<Py_ssize_t>(value.size()));
}

PyObject* key_list_to_py(const std::vector<std::string>& keys) {
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(keys.size()));
  if (list == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < keys.size(); ++i) {
    PyObject* item = bytes_to_py(keys[i]);
    if (item == nullptr ||
        PyList_SetItem(list, static_cast<Py_ssize_t>(i), item) != 0) {
      Py_XDECREF(item);
      Py_DECREF(list);
      return nullptr;
    }
  }
  return list;
}

PyObject* int_list_to_py(const std::vector<int64_t>& values) {
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(values.size()));
  if (list == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < values.size(); ++i) {
    PyObject* item = PyLong_FromLongLong(values[i]);
    if (item == nullptr ||
        PyList_SetItem(list, static_cast<Py_ssize_t>(i), item) != 0) {
      Py_XDECREF(item);
      Py_DECREF(list);
      return nullptr;
    }
  }
  return list;
}

PyObject* chunk_info_to_dict(const DramChunkInfo& info) {
  PyObject* d = PyDict_New();
  if (d == nullptr) {
    return nullptr;
  }
  dict_set(d, "key", bytes_to_py(info.key));
  dict_set_int(d, "chunk_id", info.chunk_id);
  dict_set_double(d, "ready_time", info.ready_time);
  dict_set_double(d, "last_demand_time", info.last_demand_time);
  dict_set_bool(d, "ever_used", info.ever_used);
  dict_set_bool(d, "was_ready", info.was_ready);
  if (PyErr_Occurred() != nullptr) {
    Py_DECREF(d);
    return nullptr;
  }
  return d;
}

PyObject* chunk_info_list_to_py(const std::vector<DramChunkInfo>& infos) {
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(infos.size()));
  if (list == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < infos.size(); ++i) {
    PyObject* item = chunk_info_to_dict(infos[i]);
    if (item == nullptr ||
        PyList_SetItem(list, static_cast<Py_ssize_t>(i), item) != 0) {
      Py_XDECREF(item);
      Py_DECREF(list);
      return nullptr;
    }
  }
  return list;
}

PyObject* invalidate_result_to_dict(const DramInvalidateResult& result) {
  PyObject* d = PyDict_New();
  if (d == nullptr) {
    return nullptr;
  }
  dict_set(d, "removed_keys", key_list_to_py(result.removed_keys));
  dict_set(d, "removed", chunk_info_list_to_py(result.removed));
  if (PyErr_Occurred() != nullptr) {
    Py_DECREF(d);
    return nullptr;
  }
  return d;
}

bool parse_keys(PyObject* obj, std::vector<std::string>& out) {
  PyObject* seq = PySequence_Fast(obj, "keys must be a sequence of bytes-like objects");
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

bool parse_key(PyObject* obj, std::string& out) {
  Py_buffer view;
  if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) != 0) {
    return false;
  }
  out.assign(static_cast<const char*>(view.buf),
             static_cast<size_t>(view.len));
  PyBuffer_Release(&view);
  return true;
}

bool parse_int_list(PyObject* obj, std::vector<int64_t>& out) {
  PyObject* seq = PySequence_Fast(obj, "values must be a sequence of integers");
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
    out.push_back(static_cast<int64_t>(value));
  }
  Py_DECREF(seq);
  return true;
}

// Positions list: None entries become -1 ("no position").
bool parse_positions(PyObject* obj, std::vector<int64_t>& out) {
  out.clear();
  if (obj == nullptr || obj == Py_None) {
    return true;
  }
  PyObject* seq = PySequence_Fast(
      obj, "positions must be a sequence of integers or None");
  if (seq == nullptr) {
    return false;
  }
  const Py_ssize_t n = PySequence_Size(seq);
  out.reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PySequence_GetItem(seq, i);
    if (item == nullptr) {
      Py_DECREF(seq);
      return false;
    }
    if (item == Py_None) {
      out.push_back(-1);
      Py_DECREF(item);
      continue;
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
    out.push_back(static_cast<int64_t>(value));
  }
  Py_DECREF(seq);
  return true;
}

bool parse_string(PyObject* obj, std::string& out) {
  out.clear();
  if (obj == nullptr || obj == Py_None) {
    return true;
  }
  if (PyUnicode_Check(obj)) {
    Py_ssize_t size = 0;
    const char* data = PyUnicode_AsUTF8AndSize(obj, &size);
    if (data == nullptr) {
      return false;
    }
    out.assign(data, static_cast<size_t>(size));
    return true;
  }
  return parse_key(obj, out);
}

NativeDramPool* get_pool(PyObject* self) {
  auto* obj = reinterpret_cast<DramObject*>(self);
  if (obj->pool == nullptr) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "NativeDramPool is not initialized (__init__ did not finish)");
    return nullptr;
  }
  return obj->pool;
}

template <typename Fn>
PyObject* guarded(Fn&& fn) {
  try {
    return fn();
  } catch (const std::invalid_argument& exc) {
    PyErr_SetString(PyExc_ValueError, exc.what());
    return nullptr;
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// Type implementation
// ---------------------------------------------------------------------------

int dram_init(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {"region_ptr", "num_chunks", "chunk_bytes",
                                 nullptr};
  unsigned long long region_ptr = 0;
  long long num_chunks = 0;
  long long chunk_bytes = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "KLL",
                                   const_cast<char**>(kwlist), &region_ptr,
                                   &num_chunks, &chunk_bytes)) {
    return -1;
  }
  auto* obj = reinterpret_cast<DramObject*>(self);
  if (obj->pool != nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "NativeDramPool is already initialized");
    return -1;
  }
  NativeDramPool* created = nullptr;
  std::string error;
  bool value_error = false;
  try {
    created = new NativeDramPool(static_cast<uint64_t>(region_ptr),
                                 static_cast<int64_t>(num_chunks),
                                 static_cast<int64_t>(chunk_bytes));
  } catch (const std::invalid_argument& exc) {
    error = exc.what();
    value_error = true;
  } catch (const std::exception& exc) {
    error = exc.what();
  }
  if (created == nullptr) {
    if (value_error) {
      PyErr_SetString(PyExc_ValueError, error.c_str());
    } else {
      PyErr_SetString(PyExc_RuntimeError, error.c_str());
    }
    return -1;
  }
  obj->pool = created;
  return 0;
}

void dram_dealloc(PyObject* self) {
  auto* obj = reinterpret_cast<DramObject*>(self);
  if (obj->pool != nullptr) {
    delete obj->pool;
    obj->pool = nullptr;
  }
  // Non-GC heap type with the default object allocator.
  PyObject_Free(self);
}

PyObject* dram_lookup_state(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* key_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &key_obj)) {
    return nullptr;
  }
  std::string key;
  if (!parse_key(key_obj, key)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLong(static_cast<long>(pool->lookup_state(key)));
  });
}

PyObject* dram_lookup(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* key_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &key_obj)) {
    return nullptr;
  }
  std::string key;
  if (!parse_key(key_obj, key)) {
    return nullptr;
  }
  return guarded(
      [&]() -> PyObject* { return PyBool_FromLong(pool->lookup(key) ? 1 : 0); });
}

PyObject* dram_lookup_many(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* keys_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &keys_obj)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    const std::vector<DramLookupState> states = pool->lookup_many(keys);
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(states.size()));
    if (out == nullptr) {
      return nullptr;
    }
    for (size_t i = 0; i < states.size(); ++i) {
      PyObject* item = PyLong_FromLong(static_cast<long>(states[i]));
      if (item == nullptr ||
          PyList_SetItem(out, static_cast<Py_ssize_t>(i), item) != 0) {
        Py_XDECREF(item);
        Py_DECREF(out);
        return nullptr;
      }
    }
    return out;
  });
}

PyObject* dram_is_evictable(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* key_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &key_obj)) {
    return nullptr;
  }
  std::string key;
  if (!parse_key(key_obj, key)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    const std::optional<bool> value = pool->is_evictable(key);
    if (!value.has_value()) {
      Py_RETURN_NONE;
    }
    return PyBool_FromLong(*value ? 1 : 0);
  });
}

PyObject* dram_is_invalidated(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* key_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &key_obj)) {
    return nullptr;
  }
  std::string key;
  if (!parse_key(key_obj, key)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyBool_FromLong(pool->is_invalidated(key) ? 1 : 0);
  });
}

PyObject* dram_get_num_available_chunks(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->get_num_available_chunks());
  });
}

PyObject* dram_num_free(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->num_free());
  });
}

PyObject* dram_num_evictable(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->num_evictable());
  });
}

PyObject* dram_num_write_pending(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->num_write_pending());
  });
}

PyObject* dram_num_deferred_release(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->num_deferred_release());
  });
}

PyObject* dram_num_resident(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->num_resident());
  });
}

PyObject* dram_on_request_access(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* keys_obj = nullptr;
  PyObject* req_obj = nullptr;
  PyObject* pos_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OO|O", &keys_obj, &req_obj, &pos_obj)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  std::string req_id;
  if (!parse_string(req_obj, req_id)) {
    return nullptr;
  }
  std::vector<int64_t> positions;
  if (!parse_positions(pos_obj, positions)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    pool->on_request_access(keys, req_id, positions);
    Py_RETURN_NONE;
  });
}

PyObject* dram_prepare_store(PyObject* self, PyObject* args, PyObject* kwds) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  static const char* kwlist[] = {"keys", "req_id", "positions",
                                 "protected_keys", "allow_eviction", nullptr};
  PyObject* keys_obj = nullptr;
  PyObject* req_obj = nullptr;
  PyObject* pos_obj = Py_None;
  PyObject* prot_obj = Py_None;
  int allow_eviction = 1;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|OOOp",
                                   const_cast<char**>(kwlist), &keys_obj,
                                   &req_obj, &pos_obj, &prot_obj,
                                   &allow_eviction)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  std::string req_id;
  if (!parse_string(req_obj, req_id)) {
    return nullptr;
  }
  std::vector<int64_t> positions;
  if (!parse_positions(pos_obj, positions)) {
    return nullptr;
  }
  std::vector<std::string> protected_keys;
  if (prot_obj != nullptr && prot_obj != Py_None &&
      !parse_keys(prot_obj, protected_keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    const std::optional<DramPrepareStoreResult> result = pool->prepare_store(
        keys, req_id, positions, protected_keys, allow_eviction != 0);
    if (!result.has_value()) {
      Py_RETURN_NONE;
    }
    PyObject* d = PyDict_New();
    if (d == nullptr) {
      return nullptr;
    }
    dict_set(d, "chunk_ids", int_list_to_py(result->chunk_ids));
    dict_set(d, "evicted_keys", key_list_to_py(result->evicted_keys));
    dict_set(d, "evicted", chunk_info_list_to_py(result->evicted));
    if (PyErr_Occurred() != nullptr) {
      Py_DECREF(d);
      return nullptr;
    }
    return d;
  });
}

PyObject* dram_reserve_evictions(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  long long max_count = 0;
  PyObject* prot_obj = Py_None;
  if (!PyArg_ParseTuple(args, "L|O", &max_count, &prot_obj)) {
    return nullptr;
  }
  std::vector<std::string> protected_keys;
  if (prot_obj != nullptr && prot_obj != Py_None &&
      !parse_keys(prot_obj, protected_keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return chunk_info_list_to_py(pool->reserve_evictions(
        static_cast<int64_t>(max_count), protected_keys));
  });
}

PyObject* dram_commit_evictions(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* chunks_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &chunks_obj)) {
    return nullptr;
  }
  std::vector<int64_t> chunk_ids;
  if (!parse_int_list(chunks_obj, chunk_ids)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->commit_evictions(chunk_ids));
  });
}

PyObject* dram_drop_evictions(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* chunks_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &chunks_obj)) {
    return nullptr;
  }
  std::vector<int64_t> chunk_ids;
  if (!parse_int_list(chunks_obj, chunk_ids)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->drop_evictions(chunk_ids));
  });
}

PyObject* dram_num_reserved_evictions(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->num_reserved_evictions());
  });
}

PyObject* dram_prepare_load(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* keys_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &keys_obj)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return int_list_to_py(pool->prepare_load(keys));
  });
}

PyObject* dram_complete_load(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* keys_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &keys_obj)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    const DramCompleteLoadResult result = pool->complete_load(keys);
    PyObject* d = PyDict_New();
    if (d == nullptr) {
      return nullptr;
    }
    dict_set(d, "removed_keys", key_list_to_py(result.removed_keys));
    dict_set(d, "removed", chunk_info_list_to_py(result.removed));
    if (PyErr_Occurred() != nullptr) {
      Py_DECREF(d);
      return nullptr;
    }
    return d;
  });
}

PyObject* dram_complete_store(PyObject* self, PyObject* args, PyObject* kwds) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  static const char* kwlist[] = {"keys", "success", "now", nullptr};
  PyObject* keys_obj = nullptr;
  int success = 1;
  double now = 0.0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|pd",
                                   const_cast<char**>(kwlist), &keys_obj,
                                   &success, &now)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    const DramCompleteStoreResult result =
        pool->complete_store(keys, success != 0, now);
    PyObject* d = PyDict_New();
    if (d == nullptr) {
      return nullptr;
    }
    dict_set(d, "stored_keys", key_list_to_py(result.stored_keys));
    dict_set(d, "removed_keys", key_list_to_py(result.removed_keys));
    dict_set(d, "removed", chunk_info_list_to_py(result.removed));
    if (PyErr_Occurred() != nullptr) {
      Py_DECREF(d);
      return nullptr;
    }
    return d;
  });
}

PyObject* dram_defer_write_release(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* keys_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &keys_obj)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return int_list_to_py(pool->defer_write_release(keys));
  });
}

PyObject* dram_release_deferred_write(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* chunks_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &chunks_obj)) {
    return nullptr;
  }
  std::vector<int64_t> chunk_ids;
  if (!parse_int_list(chunks_obj, chunk_ids)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return PyLong_FromLongLong(pool->release_deferred_write(chunk_ids));
  });
}

PyObject* dram_invalidate(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* keys_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &keys_obj)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return invalidate_result_to_dict(pool->invalidate(keys));
  });
}

PyObject* dram_remove(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* keys_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &keys_obj)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    return invalidate_result_to_dict(pool->remove(keys));
  });
}

PyObject* dram_on_demand(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* keys_obj = nullptr;
  double at = 0.0;
  if (!PyArg_ParseTuple(args, "Od", &keys_obj, &at)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    const std::vector<DramDemandInfo> infos = pool->on_demand(keys, at);
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(infos.size()));
    if (out == nullptr) {
      return nullptr;
    }
    for (size_t i = 0; i < infos.size(); ++i) {
      PyObject* d = PyDict_New();
      if (d == nullptr) {
        Py_DECREF(out);
        return nullptr;
      }
      dict_set(d, "key", bytes_to_py(infos[i].key));
      dict_set_double(d, "ready_time", infos[i].ready_time);
      if (PyErr_Occurred() != nullptr ||
          PyList_SetItem(out, static_cast<Py_ssize_t>(i), d) != 0) {
        Py_DECREF(d);
        Py_DECREF(out);
        return nullptr;
      }
    }
    return out;
  });
}

PyObject* dram_on_request_finished(PyObject* self, PyObject* args) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  PyObject* req_obj = nullptr;
  PyObject* keys_obj = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &req_obj, &keys_obj)) {
    return nullptr;
  }
  std::string req_id;
  if (!parse_string(req_obj, req_id)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    pool->on_request_finished(req_id, keys);
    Py_RETURN_NONE;
  });
}

PyObject* dram_reset(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    pool->reset();
    Py_RETURN_NONE;
  });
}

PyObject* dram_shutdown(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  pool->shutdown();
  Py_RETURN_NONE;
}

PyObject* dram_stats(PyObject* self, PyObject* /*args*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return guarded([&]() -> PyObject* {
    const DramStats s = pool->stats();
    PyObject* d = PyDict_New();
    if (d == nullptr) {
      return nullptr;
    }
    dict_set_int(d, "num_chunks", s.num_chunks);
    dict_set_int(d, "chunk_bytes", s.chunk_bytes);
    dict_set_int(d, "region_ptr", s.region_ptr);
    dict_set_int(d, "num_allocated", s.num_allocated);
    dict_set_int(d, "free_chunks", s.free_chunks);
    dict_set_int(d, "free_list_size", s.free_list_size);
    dict_set_int(d, "evictable_chunks", s.evictable_chunks);
    dict_set_int(d, "write_pending_chunks", s.write_pending_chunks);
    dict_set_int(d, "deferred_release_chunks", s.deferred_release_chunks);
    dict_set_int(d, "reserved_eviction_chunks", s.reserved_eviction_chunks);
    dict_set_int(d, "resident_chunks", s.resident_chunks);
    dict_set_int(d, "used_chunks", s.used_chunks);
    dict_set_int(d, "ready_chunks", s.ready_chunks);
    dict_set_int(d, "pinned_chunks", s.pinned_chunks);
    dict_set_int(d, "request_ranks", s.request_ranks);
    dict_set_int(d, "next_rank", s.next_rank);
    dict_set_bool(d, "closed", s.closed);
    dict_set_uint(d, "lookups", s.lookups);
    dict_set_uint(d, "hits", s.hits);
    dict_set_uint(d, "misses", s.misses);
    dict_set_uint(d, "store_inserts", s.store_inserts);
    dict_set_uint(d, "store_completed", s.store_completed);
    dict_set_uint(d, "store_failed", s.store_failed);
    dict_set_uint(d, "evictions", s.evictions);
    dict_set_uint(d, "eviction_commits", s.eviction_commits);
    dict_set_uint(d, "eviction_drops", s.eviction_drops);
    dict_set_uint(d, "invalidations", s.invalidations);
    dict_set_uint(d, "deferred_writes", s.deferred_writes);
    dict_set_uint(d, "deferred_released", s.deferred_released);
    dict_set_uint(d, "demands", s.demands);
    dict_set_uint(d, "first_demands", s.first_demands);
    if (PyErr_Occurred() != nullptr) {
      Py_DECREF(d);
      return nullptr;
    }
    return d;
  });
}

PyObject* dram_get_closed(PyObject* self, void* /*closure*/) {
  NativeDramPool* pool = get_pool(self);
  if (pool == nullptr) {
    return nullptr;
  }
  return PyBool_FromLong(pool->closed() ? 1 : 0);
}

PyMethodDef dram_methods[] = {
    {"lookup_state", dram_lookup_state, METH_VARARGS,
     "lookup_state(key: bytes) -> int\n\n"
     "0 = miss, 1 = hit, 2 = write-pending, 3 = invalidated."},
    {"lookup", dram_lookup, METH_VARARGS,
     "lookup(key: bytes) -> bool\n\nWhether the key is ready to be read."},
    {"lookup_many", dram_lookup_many, METH_VARARGS,
     "lookup_many(keys) -> list[int]\n\nBatch lookup returning states."},
    {"is_evictable", dram_is_evictable, METH_VARARGS,
     "is_evictable(key: bytes) -> bool | None\n\n"
     "None if absent, else whether the chunk is ready with ref_cnt == 0."},
    {"is_invalidated", dram_is_invalidated, METH_VARARGS,
     "is_invalidated(key: bytes) -> bool\n\n"
     "Whether an invalidated chunk of the key waits for its transfers."},
    {"get_num_available_chunks", dram_get_num_available_chunks, METH_NOARGS,
     "get_num_available_chunks() -> int\n\nFree plus evictable chunks."},
    {"num_free", dram_num_free, METH_NOARGS,
     "num_free() -> int\n\nAllocatable free chunks."},
    {"num_evictable", dram_num_evictable, METH_NOARGS,
     "num_evictable() -> int\n\nReady chunks with ref_cnt == 0."},
    {"num_write_pending", dram_num_write_pending, METH_NOARGS,
     "num_write_pending() -> int\n\nChunks with an in-flight store."},
    {"num_deferred_release", dram_num_deferred_release, METH_NOARGS,
     "num_deferred_release() -> int\n\nFailed-promotion chunks awaiting release."},
    {"num_resident", dram_num_resident, METH_NOARGS,
     "num_resident() -> int\n\nAllocated chunks not in the free pool."},
    {"on_request_access", dram_on_request_access, METH_VARARGS,
     "on_request_access(keys, req_id, positions=None) -> None\n\n"
     "Raise resident keys' recency rank to (request_rank, -position)."},
    {"prepare_store", reinterpret_cast<PyCFunction>(dram_prepare_store),
     METH_VARARGS | METH_KEYWORDS,
     "prepare_store(keys, req_id='', positions=None, protected_keys=None, "
     "allow_eviction=True) -> dict | None\n\n"
     "Evict LRU unpinned ready chunks as needed and allocate slots. Returns "
     "{chunk_ids, evicted_keys, evicted}, or None when eviction cannot be "
     "satisfied (no state changes in that case). With allow_eviction=False "
     "it allocates from free slots only and returns None when the offer "
     "does not fit."},
    {"reserve_evictions", dram_reserve_evictions, METH_VARARGS,
     "reserve_evictions(max_count, protected_keys=None) -> list[dict]\n\n"
     "Atomically retain up to max_count LRU evictable chunks (skipping "
     "protected_keys) as eviction victims. Returns their chunk info in LRU "
     "order; the slots stay out of the free pool until commit_evictions() "
     "or drop_evictions()."},
    {"commit_evictions", dram_commit_evictions, METH_VARARGS,
     "commit_evictions(chunk_ids) -> int\n\n"
     "Release reserved eviction slots whose SSD copy is available."},
    {"drop_evictions", dram_drop_evictions, METH_VARARGS,
     "drop_evictions(chunk_ids) -> int\n\n"
     "Release reserved eviction slots whose copy was discarded."},
    {"num_reserved_evictions", dram_num_reserved_evictions, METH_NOARGS,
     "num_reserved_evictions() -> int\n\nSlots currently retained as "
     "eviction victims."},
    {"prepare_load", dram_prepare_load, METH_VARARGS,
     "prepare_load(keys) -> list[int]\n\nPin chunks and return their ids."},
    {"complete_load", dram_complete_load, METH_VARARGS,
     "complete_load(keys) -> dict\n\n"
     "Unpin chunks; returns {removed_keys, removed} for invalidated chunks "
     "dropped at last release."},
    {"complete_store", reinterpret_cast<PyCFunction>(dram_complete_store),
     METH_VARARGS | METH_KEYWORDS,
     "complete_store(keys, success=True, now=0.0) -> dict\n\n"
     "Make successful writes ready (or remove failed/invalidated ones); "
     "returns {stored_keys, removed_keys, removed}."},
    {"defer_write_release", dram_defer_write_release, METH_VARARGS,
     "defer_write_release(keys) -> list[int]\n\n"
     "Fail pending writes while holding their chunks out of the free pool."},
    {"release_deferred_write", dram_release_deferred_write, METH_VARARGS,
     "release_deferred_write(chunk_ids) -> int\n\nReturn held chunks to the "
     "free pool."},
    {"invalidate", dram_invalidate, METH_VARARGS,
     "invalidate(keys) -> dict\n\n"
     "Drop unpinned chunks, mark pinned ones invalidated."},
    {"remove", dram_remove, METH_VARARGS,
     "remove(keys) -> dict\n\nUnconditionally remove indexed keys."},
    {"on_demand", dram_on_demand, METH_VARARGS,
     "on_demand(keys, at) -> list[dict]\n\n"
     "Record demand; returns newly demanded keys with their ready_time."},
    {"on_request_finished", dram_on_request_finished, METH_VARARGS,
     "on_request_finished(req_id, keys_tail_to_head) -> None\n\n"
     "Drop the request's provisional rank and refresh recency tail-to-head."},
    {"reset", dram_reset, METH_NOARGS,
     "reset() -> None\n\nClear all residency and recency state."},
    {"shutdown", dram_shutdown, METH_NOARGS,
     "shutdown() -> None\n\nStop accepting work. Idempotent."},
    {"stats", dram_stats, METH_NOARGS,
     "stats() -> dict\n\nResidency snapshot and cumulative counters."},
    {nullptr, nullptr, 0, nullptr},
};

PyGetSetDef dram_getset[] = {
    {"closed", dram_get_closed, nullptr, "Whether shutdown() ran.", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyType_Slot dram_slots[] = {
    {Py_tp_new, reinterpret_cast<void*>(PyType_GenericNew)},
    {Py_tp_init, reinterpret_cast<void*>(dram_init)},
    {Py_tp_dealloc, reinterpret_cast<void*>(dram_dealloc)},
    {Py_tp_methods, reinterpret_cast<void*>(dram_methods)},
    {Py_tp_getset, reinterpret_cast<void*>(dram_getset)},
    {Py_tp_doc,
     const_cast<char*>(
         "Native DRAM primary-tier slot pool.\n\n"
         "NativeDramPool(region_ptr, num_chunks, chunk_bytes) owns DRAM slot "
         "allocation, the key index, reference counts, write-pending state and "
         "the request-rank LRU eviction order. It moves no bytes.")},
    {0, nullptr},
};

PyType_Spec dram_spec = {
    "fs_io_C.NativeDramPool",
    sizeof(DramObject),
    0,
    Py_TPFLAGS_DEFAULT,
    dram_slots,
};

}  // namespace

int native_kv_dram_init_module(PyObject* module) {
  PyObject* type = PyType_FromSpec(&dram_spec);
  if (type == nullptr) {
    return -1;
  }
  if (PyModule_AddObjectRef(module, "NativeDramPool", type) < 0) {
    Py_DECREF(type);
    return -1;
  }
  Py_DECREF(type);
  return 0;
}
