// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// CPython bindings for the native KV cache engine.  The extension is compiled
// into the existing `fs_io_C` target, so no new build entry is needed.

#include "native_kv_cache.h"

#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {

using vllm_native_kv::EngineStats;
using vllm_native_kv::FinishedJob;
using vllm_native_kv::NativeKVEngine;
using vllm_native_kv::StoreOutcome;

struct EngineObject {
  PyObject_HEAD
  NativeKVEngine* engine;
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

inline void dict_set_uint(PyObject* dict, const char* key, unsigned long long value) {
  dict_set(dict, key, PyLong_FromUnsignedLongLong(value));
}

inline void dict_set_double(PyObject* dict, const char* key, double value) {
  dict_set(dict, key, PyFloat_FromDouble(value));
}

inline void dict_set_bool(PyObject* dict, const char* key, bool value) {
  dict_set(dict, key, PyBool_FromLong(value ? 1 : 0));
}

inline void dict_set_str(PyObject* dict, const char* key, const char* value) {
  dict_set(dict, key, PyUnicode_FromString(value));
}

PyObject* key_list_to_py(const std::vector<std::string>& keys) {
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(keys.size()));
  if (list == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < keys.size(); ++i) {
    PyObject* item = PyBytes_FromStringAndSize(
        keys[i].data(), static_cast<Py_ssize_t>(keys[i].size()));
    if (item == nullptr) {
      Py_DECREF(list);
      return nullptr;
    }
    if (PyList_SetItem(list, static_cast<Py_ssize_t>(i), item) != 0) {
      Py_DECREF(list);
      return nullptr;
    }
  }
  return list;
}

const char* store_outcome_name(StoreOutcome outcome) {
  switch (outcome) {
    case StoreOutcome::kPublished:
      return "published";
    case StoreOutcome::kReplica:
      return "replica";
    case StoreOutcome::kInflightDuplicate:
      return "inflight_duplicate";
    case StoreOutcome::kFailed:
      return "failed";
  }
  return "failed";
}

PyObject* store_outcome_list_to_py(const std::vector<StoreOutcome>& outcomes) {
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(outcomes.size()));
  if (list == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < outcomes.size(); ++i) {
    PyObject* item = PyUnicode_FromString(store_outcome_name(outcomes[i]));
    if (item == nullptr) {
      Py_DECREF(list);
      return nullptr;
    }
    if (PyList_SetItem(list, static_cast<Py_ssize_t>(i), item) != 0) {
      Py_DECREF(list);
      return nullptr;
    }
  }
  return list;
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

bool parse_job_id(PyObject* obj, int64_t& out) {
  PyObject* index = PyNumber_Index(obj);
  if (index == nullptr) {
    return false;
  }
  const long long value = PyLong_AsLongLong(index);
  Py_DECREF(index);
  if (value == -1 && PyErr_Occurred() != nullptr) {
    return false;
  }
  out = static_cast<int64_t>(value);
  return true;
}

NativeKVEngine* get_engine(PyObject* self) {
  auto* obj = reinterpret_cast<EngineObject*>(self);
  if (obj->engine == nullptr) {
    PyErr_SetString(PyExc_RuntimeError,
                    "NativeKVEngine is not initialized (__init__ did not finish)");
    return nullptr;
  }
  return obj->engine;
}

PyObject* finished_to_dict(const FinishedJob& job) {
  PyObject* d = PyDict_New();
  if (d == nullptr) {
    return nullptr;
  }
  dict_set_int(d, "job_id", job.job_id);
  dict_set_bool(d, "is_load", job.is_load);
  dict_set_bool(d, "success", job.success);
  dict_set(d, "successful_keys", key_list_to_py(job.successful_keys));
  dict_set(d, "store_outcomes", store_outcome_list_to_py(job.store_outcomes));
  dict_set(d, "evicted_keys", key_list_to_py(job.evicted_keys));
  dict_set_int(d, "transfer_bytes", job.transfer_bytes);
  dict_set_double(d, "transfer_time", job.transfer_time);
  dict_set_double(d, "queue_time", job.queue_time);
  dict_set_double(d, "wait_time", job.wait_time);
  dict_set_double(d, "finished_at", job.finished_at);
  return d;
}

// ---------------------------------------------------------------------------
// Type implementation
// ---------------------------------------------------------------------------

int engine_init(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {
      "path",
      "num_slots",
      "slot_bytes",
      "region_ptr",
      "region_chunks",
      "chunk_bytes",
      "read_threads",
      "write_threads",
      "max_inflight_jobs",
      "use_o_direct",
      "alignment",
      "test_fail_thread_start_at",
      "read_parallel_min_chunks",
      "read_sub_batch_chunks",
      "read_max_parallel_batches",
      "read_max_inflight_chunks",
      "read_max_inflight_bytes",
      "read_congestion_min_jobs",
      nullptr,
  };
  const char* path = nullptr;
  long long num_slots = 0;
  long long slot_bytes = 0;
  unsigned long long region_ptr = 0;
  long long region_chunks = 0;
  long long chunk_bytes = 0;
  int read_threads = 2;
  int write_threads = 2;
  int max_inflight_jobs = 64;
  int use_o_direct = -1;
  long long alignment = 4096;
  int test_fail_thread_start_at = -1;
  int read_parallel_min_chunks = 0;
  int read_sub_batch_chunks = 32;
  int read_max_parallel_batches = 2;
  long long read_max_inflight_chunks = 0;
  long long read_max_inflight_bytes = 0;
  int read_congestion_min_jobs = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "sLLKLLiii|iLiiiiLLi",
                                   const_cast<char**>(kwlist), &path,
                                   &num_slots, &slot_bytes, &region_ptr,
                                   &region_chunks, &chunk_bytes, &read_threads,
                                   &write_threads, &max_inflight_jobs,
                                   &use_o_direct, &alignment,
                                   &test_fail_thread_start_at,
                                   &read_parallel_min_chunks,
                                   &read_sub_batch_chunks,
                                   &read_max_parallel_batches,
                                   &read_max_inflight_chunks,
                                   &read_max_inflight_bytes,
                                   &read_congestion_min_jobs)) {
    return -1;
  }
  auto* obj = reinterpret_cast<EngineObject*>(self);
  if (obj->engine != nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "NativeKVEngine is already initialized");
    return -1;
  }

  NativeKVEngine* created = nullptr;
  std::string error;
  bool value_error = false;
  Py_BEGIN_ALLOW_THREADS
  try {
    created = new NativeKVEngine(
        path, static_cast<int64_t>(num_slots), static_cast<int64_t>(slot_bytes),
        static_cast<uint64_t>(region_ptr), static_cast<int64_t>(region_chunks),
        static_cast<int64_t>(chunk_bytes), read_threads, write_threads,
        max_inflight_jobs, use_o_direct, static_cast<int64_t>(alignment),
        test_fail_thread_start_at, read_parallel_min_chunks,
        read_sub_batch_chunks, read_max_parallel_batches,
        static_cast<int64_t>(read_max_inflight_chunks),
        static_cast<int64_t>(read_max_inflight_bytes),
        read_congestion_min_jobs);
  } catch (const std::invalid_argument& exc) {
    error = exc.what();
    value_error = true;
  } catch (const std::exception& exc) {
    error = exc.what();
  }
  Py_END_ALLOW_THREADS
  if (created == nullptr) {
    if (value_error) {
      PyErr_SetString(PyExc_ValueError, error.c_str());
    } else {
      PyErr_SetString(PyExc_RuntimeError, error.c_str());
    }
    return -1;
  }
  obj->engine = created;
  return 0;
}

void engine_dealloc(PyObject* self) {
  auto* obj = reinterpret_cast<EngineObject*>(self);
  if (obj->engine != nullptr) {
    obj->engine->shutdown();
    delete obj->engine;
    obj->engine = nullptr;
  }
  // Non-GC heap type with the default object allocator.
  PyObject_Free(self);
}

PyObject* engine_lookup(PyObject* self, PyObject* args) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  PyObject* key_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &key_obj)) {
    return nullptr;
  }
  Py_buffer view;
  if (PyObject_GetBuffer(key_obj, &view, PyBUF_SIMPLE) != 0) {
    return nullptr;
  }
  std::string key(static_cast<const char*>(view.buf),
                  static_cast<size_t>(view.len));
  PyBuffer_Release(&view);
  bool hit = false;
  try {
    hit = engine->lookup(key);
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  return PyBool_FromLong(hit ? 1 : 0);
}

PyObject* engine_lookup_many(PyObject* self, PyObject* args) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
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
  std::vector<bool> hits;
  try {
    hits = engine->lookup_many(keys);
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  PyObject* out = PyList_New(static_cast<Py_ssize_t>(hits.size()));
  if (out == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < hits.size(); ++i) {
    if (PyList_SetItem(out, static_cast<Py_ssize_t>(i),
                       PyBool_FromLong(hits[i] ? 1 : 0)) != 0) {
      Py_DECREF(out);
      return nullptr;
    }
  }
  return out;
}

PyObject* engine_submit(PyObject* self, PyObject* args, bool is_load) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  PyObject* job_id_obj = nullptr;
  PyObject* keys_obj = nullptr;
  PyObject* chunks_obj = nullptr;
  if (!PyArg_ParseTuple(args, "OOO", &job_id_obj, &keys_obj, &chunks_obj)) {
    return nullptr;
  }
  int64_t job_id = 0;
  if (!parse_job_id(job_id_obj, job_id)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  std::vector<int64_t> chunk_ids;
  if (!parse_int_list(chunks_obj, chunk_ids)) {
    return nullptr;
  }
  if (keys.size() != chunk_ids.size()) {
    PyErr_Format(PyExc_ValueError,
                 "keys and chunk_ids must have the same length (got %zu and %zu)",
                 keys.size(), chunk_ids.size());
    return nullptr;
  }
  bool accepted = false;
  try {
    accepted = is_load ? engine->submit_load(job_id, std::move(keys),
                                             std::move(chunk_ids))
                       : engine->submit_store(job_id, std::move(keys),
                                              std::move(chunk_ids));
  } catch (const std::invalid_argument& exc) {
    PyErr_SetString(PyExc_ValueError, exc.what());
    return nullptr;
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  return PyBool_FromLong(accepted ? 1 : 0);
}

PyObject* engine_probe_many(PyObject* self, PyObject* args) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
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
  std::vector<bool> hits;
  try {
    hits = engine->probe_many(keys);
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  PyObject* out = PyList_New(static_cast<Py_ssize_t>(hits.size()));
  if (out == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < hits.size(); ++i) {
    if (PyList_SetItem(out, static_cast<Py_ssize_t>(i),
                       PyBool_FromLong(hits[i] ? 1 : 0)) != 0) {
      Py_DECREF(out);
      return nullptr;
    }
  }
  return out;
}

PyObject* engine_submit_store(PyObject* self, PyObject* args) {
  return engine_submit(self, args, false);
}

PyObject* engine_submit_load(PyObject* self, PyObject* args) {
  return engine_submit(self, args, true);
}

PyObject* engine_poll_finished(PyObject* self, PyObject* /*args*/) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  std::vector<FinishedJob> finished;
  try {
    finished = engine->poll_finished();
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  PyObject* out = PyList_New(static_cast<Py_ssize_t>(finished.size()));
  if (out == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < finished.size(); ++i) {
    PyObject* d = finished_to_dict(finished[i]);
    if (d == nullptr) {
      Py_DECREF(out);
      return nullptr;
    }
    if (PyList_SetItem(out, static_cast<Py_ssize_t>(i), d) != 0) {
      Py_DECREF(out);
      return nullptr;
    }
  }
  return out;
}

PyObject* engine_drain(PyObject* self, PyObject* args) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  double timeout = -1.0;
  if (!PyArg_ParseTuple(args, "|d", &timeout)) {
    return nullptr;
  }
  bool drained = false;
  Py_BEGIN_ALLOW_THREADS
  drained = engine->drain(timeout);
  Py_END_ALLOW_THREADS
  return PyBool_FromLong(drained ? 1 : 0);
}

PyObject* engine_clear_index(PyObject* self, PyObject* /*args*/) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  try {
    engine->clear_index();
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* engine_adopt_ready(PyObject* self, PyObject* args) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  PyObject* keys_obj = nullptr;
  PyObject* slots_obj = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &keys_obj, &slots_obj)) {
    return nullptr;
  }
  std::vector<std::string> keys;
  if (!parse_keys(keys_obj, keys)) {
    return nullptr;
  }
  std::vector<int64_t> slots;
  if (!parse_int_list(slots_obj, slots)) {
    return nullptr;
  }
  bool adopted = false;
  try {
    adopted = engine->adopt_ready(keys, slots);
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  return PyBool_FromLong(adopted ? 1 : 0);
}

PyObject* engine_set_io_paused(PyObject* self, PyObject* args) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  int pause_reads = 0;
  int pause_writes = 0;
  if (!PyArg_ParseTuple(args, "|pp", &pause_reads, &pause_writes)) {
    return nullptr;
  }
  try {
    engine->set_io_paused(pause_reads != 0, pause_writes != 0);
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* engine_cancel_load(PyObject* self, PyObject* args) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  PyObject* job_id_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &job_id_obj)) {
    return nullptr;
  }
  int64_t job_id = 0;
  if (!parse_job_id(job_id_obj, job_id)) {
    return nullptr;
  }
  bool cancelled = false;
  try {
    cancelled = engine->cancel_load(job_id);
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  return PyBool_FromLong(cancelled ? 1 : 0);
}

PyObject* engine_set_read_batch_delay(PyObject* self, PyObject* args) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  PyObject* job_id_obj = nullptr;
  unsigned long long batch_index = 0;
  double seconds = 0.0;
  if (!PyArg_ParseTuple(args, "OKd", &job_id_obj, &batch_index, &seconds)) {
    return nullptr;
  }
  int64_t job_id = 0;
  if (!parse_job_id(job_id_obj, job_id)) {
    return nullptr;
  }
  try {
    engine->set_read_batch_delay(job_id, static_cast<size_t>(batch_index),
                                 seconds);
  } catch (const std::invalid_argument& exc) {
    PyErr_SetString(PyExc_ValueError, exc.what());
    return nullptr;
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* engine_shutdown(PyObject* self, PyObject* /*args*/) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  Py_BEGIN_ALLOW_THREADS
  engine->shutdown();
  Py_END_ALLOW_THREADS
  Py_RETURN_NONE;
}

PyObject* engine_stats(PyObject* self, PyObject* /*args*/) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  EngineStats s;
  try {
    s = engine->stats();
  } catch (const std::exception& exc) {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
    return nullptr;
  }
  PyObject* d = PyDict_New();
  if (d == nullptr) {
    return nullptr;
  }
  dict_set_int(d, "num_slots", s.num_slots);
  dict_set_int(d, "slot_bytes", s.slot_bytes);
  dict_set_int(d, "slot_stride", s.slot_stride);
  dict_set_int(d, "capacity_bytes", s.capacity_bytes);
  dict_set_int(d, "file_size_bytes", s.file_size_bytes);
  dict_set_int(d, "region_chunks", s.region_chunks);
  dict_set_int(d, "read_threads", s.read_threads);
  dict_set_int(d, "write_threads", s.write_threads);
  dict_set_int(d, "max_inflight_jobs", s.max_inflight_jobs);
  dict_set_bool(d, "use_o_direct", s.use_o_direct);
  dict_set_bool(d, "o_direct_supported", s.o_direct_supported);
  dict_set_int(d, "o_direct_requested", s.o_direct_requested);
  dict_set_bool(d, "preallocated", s.preallocated);
  dict_set_bool(d, "closed", s.closed);
  dict_set_bool(d, "paused_reads", s.paused_reads);
  dict_set_bool(d, "paused_writes", s.paused_writes);
  dict_set_int(d, "last_errno", s.last_errno);
  dict_set_int(d, "ready_slots", s.ready_slots);
  dict_set_int(d, "writing_slots", s.writing_slots);
  dict_set_int(d, "pinned_slots", s.pinned_slots);
  dict_set_int(d, "free_slots", s.free_slots);
  dict_set_int(d, "resident_bytes", s.resident_bytes);
  dict_set_int(d, "inflight_read_jobs", s.inflight_read_jobs);
  dict_set_int(d, "inflight_write_jobs", s.inflight_write_jobs);
  dict_set_int(d, "queued_read_jobs", s.queued_read_jobs);
  dict_set_int(d, "queued_write_jobs", s.queued_write_jobs);
  dict_set_int(d, "pending_read_jobs", s.pending_read_jobs);
  dict_set_int(d, "pending_write_jobs", s.pending_write_jobs);
  dict_set_uint(d, "lookups", s.lookups);
  dict_set_uint(d, "hits", s.hits);
  dict_set_uint(d, "misses", s.misses);
  dict_set_uint(d, "store_jobs", s.store_jobs);
  dict_set_uint(d, "load_jobs", s.load_jobs);
  dict_set_uint(d, "completed_jobs", s.completed_jobs);
  dict_set_uint(d, "failed_jobs", s.failed_jobs);
  dict_set_uint(d, "store_bytes", s.store_bytes);
  dict_set_uint(d, "load_bytes", s.load_bytes);
  dict_set_uint(d, "duplicate_writes", s.duplicate_writes);
  dict_set_uint(d, "evictions", s.evictions);
  dict_set_uint(d, "short_reads", s.short_reads);
  dict_set_uint(d, "short_writes", s.short_writes);
  dict_set_uint(d, "io_errors", s.io_errors);
  dict_set_uint(d, "queue_rejections", s.queue_rejections);
  dict_set_uint(d, "read_batches_dispatched", s.read_batches_dispatched);
  dict_set_uint(d, "read_batches_completed", s.read_batches_completed);
  dict_set_uint(d, "read_batches_cancelled", s.read_batches_cancelled);
  dict_set_uint(d, "cancelled_read_jobs", s.cancelled_read_jobs);
  dict_set_int(d, "parallel_read_jobs", s.parallel_read_jobs);
  dict_set_int(d, "queued_read_tasks", s.queued_read_tasks);
  dict_set_int(d, "running_read_tasks", s.running_read_tasks);
  dict_set_int(d, "inflight_read_chunks", s.inflight_read_chunks);
  dict_set_int(d, "inflight_read_bytes", s.inflight_read_bytes);
  dict_set_int(d, "peak_inflight_read_chunks", s.peak_inflight_read_chunks);
  dict_set_int(d, "peak_inflight_read_bytes", s.peak_inflight_read_bytes);
  return d;
}

PyObject* engine_get_path(PyObject* self, void* /*closure*/) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  return PyUnicode_FromString(engine->path().c_str());
}

PyObject* engine_get_io_mode(PyObject* self, void* /*closure*/) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  return PyUnicode_FromString(engine->stats().use_o_direct ? "o_direct"
                                                          : "buffered");
}

PyObject* engine_get_closed(PyObject* self, void* /*closure*/) {
  NativeKVEngine* engine = get_engine(self);
  if (engine == nullptr) {
    return nullptr;
  }
  return PyBool_FromLong(engine->closed() ? 1 : 0);
}

PyMethodDef engine_methods[] = {
    {"lookup", engine_lookup, METH_VARARGS,
     "lookup(key: bytes) -> bool\n\nWhether the key is published (ready) in the cache."},
    {"lookup_many", engine_lookup_many, METH_VARARGS,
     "lookup_many(keys: list[bytes]) -> list[bool]\n\nBatch lookup."},
    {"probe_many", engine_probe_many, METH_VARARGS,
     "probe_many(keys: list[bytes]) -> list[bool]\n\n"
     "Batch availability probe that does not update lookup/hit/miss counters."},
    {"submit_store", engine_submit_store, METH_VARARGS,
     "submit_store(job_id, keys, chunk_ids) -> bool\n\n"
     "Queue DRAM chunk -> SSD slot writes. Returns False when the write queue "
     "is full (max_inflight_jobs unreclaimed store jobs)."},
    {"submit_load", engine_submit_load, METH_VARARGS,
     "submit_load(job_id, keys, chunk_ids) -> bool\n\n"
     "Queue SSD slot -> DRAM chunk reads. Returns False when the read queue "
     "is full."},
    {"poll_finished", engine_poll_finished, METH_NOARGS,
     "poll_finished() -> list[dict]\n\nReap finished jobs and free their "
     "in-flight budget. Store results carry `store_outcomes`, one "
     "'published'|'replica'|'inflight_duplicate'|'failed' code per submitted "
     "key."},
    {"drain", engine_drain, METH_VARARGS,
     "drain(timeout: float | None = None) -> bool\n\n"
     "Block until no queued or executing job remains."},
    {"clear_index", engine_clear_index, METH_NOARGS,
     "clear_index() -> None\n\nDrop the key index (requires drained I/O)."},
    {"adopt_ready", engine_adopt_ready, METH_VARARGS,
     "adopt_ready(keys: list[bytes], slots: list[int]) -> bool\n\n"
     "Adopt pre-existing on-disk slot contents into the key index without "
     "I/O. Returns False (no changes) when the batch is invalid: mismatched "
     "lengths, duplicate or already-indexed keys, duplicate/out-of-range or "
     "occupied slots."},
    {"set_io_paused", engine_set_io_paused, METH_VARARGS,
     "set_io_paused(reads: bool = False, writes: bool = False) -> None\n\n"
     "Diagnostic gate for deterministic concurrency tests."},
    {"cancel_load", engine_cancel_load, METH_VARARGS,
     "cancel_load(job_id) -> bool\n\n"
     "Cancel an unfinished load job.  Stops dispatching its remaining "
     "sub-batches, lets running sub-batches finish and reports one failed "
     "FinishedJob with the contiguous prefix read so far.  Returns False for "
     "an unknown, finished or duplicate cancel."},
    {"set_read_batch_delay", engine_set_read_batch_delay, METH_VARARGS,
     "set_read_batch_delay(job_id, batch_index, seconds) -> None\n\n"
     "Diagnostic one-shot delay before a parallel sub-batch starts."},
    {"shutdown", engine_shutdown, METH_NOARGS,
     "shutdown() -> None\n\nStop accepting work, finish queued jobs, join "
     "workers and close the slot file. Idempotent."},
    {"stats", engine_stats, METH_NOARGS,
     "stats() -> dict\n\nEngine counters and residency snapshot."},
    {nullptr, nullptr, 0, nullptr},
};

PyGetSetDef engine_getset[] = {
    {"path", engine_get_path, nullptr, "Slot file path.", nullptr},
    {"io_mode", engine_get_io_mode, nullptr,
     "Actual recorded I/O mode: 'o_direct' or 'buffered'.", nullptr},
    {"closed", engine_get_closed, nullptr, "Whether shutdown() ran.", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyType_Slot engine_slots[] = {
    {Py_tp_new, reinterpret_cast<void*>(PyType_GenericNew)},
    {Py_tp_init, reinterpret_cast<void*>(engine_init)},
    {Py_tp_dealloc, reinterpret_cast<void*>(engine_dealloc)},
    {Py_tp_methods, reinterpret_cast<void*>(engine_methods)},
    {Py_tp_getset, reinterpret_cast<void*>(engine_getset)},
    {Py_tp_doc,
     const_cast<char*>(
         "Fixed-capacity native KV cache slot engine.\n\n"
         "NativeKVEngine(path, num_slots, slot_bytes, region_ptr, "
         "region_chunks, chunk_bytes, read_threads=2, write_threads=2, "
         "max_inflight_jobs=64, use_o_direct=-1, alignment=4096, "
         "read_parallel_min_chunks=0, read_sub_batch_chunks=32, "
         "read_max_parallel_batches=2, read_max_inflight_chunks=0, "
         "read_max_inflight_bytes=0, read_congestion_min_jobs=0)")},
    {0, nullptr},
};

PyType_Spec engine_spec = {
    "fs_io_C.NativeKVEngine",
    sizeof(EngineObject),
    0,
    Py_TPFLAGS_DEFAULT,
    engine_slots,
};

}  // namespace

int native_kv_cache_init_module(PyObject* module) {
  PyObject* type = PyType_FromSpec(&engine_spec);
  if (type == nullptr) {
    return -1;
  }
  if (PyModule_AddObjectRef(module, "NativeKVEngine", type) < 0) {
    Py_DECREF(type);
    return -1;
  }
  Py_DECREF(type);
  return 0;
}
