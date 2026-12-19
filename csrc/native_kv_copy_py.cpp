// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// CPython bindings for the native cross-layer copy plan.  The extension is
// compiled into the existing `fs_io_C` target, so no new build entry is needed.

#include "native_kv_copy.h"

#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using vllm_native_kv::NativeCopyPlan;
using vllm_native_kv::NativeCopyRef;
using vllm_native_kv::NativeCopyRows;

struct PlanObject {
  PyObject_HEAD
  NativeCopyPlan* plan;
};

struct HeldBuffer {
  Py_buffer view{};
  bool held = false;

  ~HeldBuffer() {
    if (held) {
      PyBuffer_Release(&view);
    }
  }

  bool acquire(PyObject* obj, int flags) {
    if (held) {
      PyBuffer_Release(&view);
      held = false;
    }
    if (PyObject_GetBuffer(obj, &view, flags) != 0) {
      return false;
    }
    held = true;
    return true;
  }
};

void set_copy_error(const std::exception& exc) {
  if (dynamic_cast<const std::invalid_argument*>(&exc) != nullptr ||
      dynamic_cast<const std::length_error*>(&exc) != nullptr ||
      dynamic_cast<const std::out_of_range*>(&exc) != nullptr) {
    PyErr_SetString(PyExc_ValueError, exc.what());
  } else {
    PyErr_SetString(PyExc_RuntimeError, exc.what());
  }
}

bool as_u64(PyObject* obj, uint64_t& out, const char* what) {
  PyObject* index = PyNumber_Index(obj);
  if (index == nullptr) {
    return false;
  }
  const unsigned long long value = PyLong_AsUnsignedLongLong(index);
  Py_DECREF(index);
  if (value == static_cast<unsigned long long>(-1) &&
      PyErr_Occurred() != nullptr) {
    if (PyErr_ExceptionMatches(PyExc_OverflowError)) {
      PyErr_Clear();
      PyErr_Format(PyExc_ValueError, "%s must be a non-negative integer", what);
    }
    return false;
  }
  out = static_cast<uint64_t>(value);
  return true;
}

bool as_i64(PyObject* obj, int64_t& out, const char* what) {
  PyObject* index = PyNumber_Index(obj);
  if (index == nullptr) {
    return false;
  }
  const long long value = PyLong_AsLongLong(index);
  Py_DECREF(index);
  if (value == -1 && PyErr_Occurred() != nullptr) {
    if (PyErr_ExceptionMatches(PyExc_OverflowError)) {
      PyErr_Clear();
      PyErr_Format(PyExc_ValueError, "%s is out of range", what);
    }
    return false;
  }
  out = static_cast<int64_t>(value);
  return true;
}

bool parse_rows(PyObject* obj, std::vector<NativeCopyRows>& out) {
  PyObject* seq = PySequence_Fast(
      obj, "rows must be a sequence of (base, stride, size, num_rows)");
  if (seq == nullptr) {
    return false;
  }
  const Py_ssize_t n = PySequence_Size(seq);
  if (n < 0) {
    Py_DECREF(seq);
    return false;
  }
  out.reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PySequence_GetItem(seq, i);
    if (item == nullptr) {
      Py_DECREF(seq);
      return false;
    }
    PyObject* fields = PySequence_Fast(
        item, "row must be a (base, stride, size, num_rows) sequence");
    Py_DECREF(item);
    if (fields == nullptr) {
      Py_DECREF(seq);
      return false;
    }
    if (PySequence_Size(fields) != 4) {
      Py_DECREF(fields);
      Py_DECREF(seq);
      PyErr_SetString(PyExc_ValueError,
                      "row must be a (base, stride, size, num_rows) sequence");
      return false;
    }
    PyObject* values[4];
    bool ok = true;
    for (int k = 0; k < 4; ++k) {
      values[k] = PySequence_GetItem(fields, k);
      if (values[k] == nullptr) {
        ok = false;
        break;
      }
    }
    Py_DECREF(fields);
    if (!ok) {
      for (int k = 0; k < 4; ++k) {
        if (values[k] != nullptr) {
          Py_DECREF(values[k]);
        }
      }
      Py_DECREF(seq);
      return false;
    }
    NativeCopyRows row;
    ok = as_u64(values[0], row.base, "row base") &&
         as_u64(values[1], row.stride, "row stride") &&
         as_u64(values[2], row.size, "row size") &&
         as_i64(values[3], row.num_rows, "row num_rows");
    for (int k = 0; k < 4; ++k) {
      Py_DECREF(values[k]);
    }
    if (!ok) {
      Py_DECREF(seq);
      return false;
    }
    out.push_back(row);
  }
  Py_DECREF(seq);
  return true;
}

bool parse_groups(PyObject* obj,
                  std::vector<std::vector<NativeCopyRef>>& out) {
  PyObject* seq = PySequence_Fast(
      obj, "groups must be a sequence of groups (each a sequence of refs)");
  if (seq == nullptr) {
    return false;
  }
  const Py_ssize_t n = PySequence_Size(seq);
  if (n < 0) {
    Py_DECREF(seq);
    return false;
  }
  out.reserve(static_cast<size_t>(n));
  for (Py_ssize_t g = 0; g < n; ++g) {
    PyObject* group_item = PySequence_GetItem(seq, g);
    if (group_item == nullptr) {
      Py_DECREF(seq);
      return false;
    }
    PyObject* group = PySequence_Fast(
        group_item, "group must be a sequence of (tensor_idx, page_size_bytes"
                    ", cpu_offset=0) refs");
    Py_DECREF(group_item);
    if (group == nullptr) {
      Py_DECREF(seq);
      return false;
    }
    const Py_ssize_t n_refs = PySequence_Size(group);
    std::vector<NativeCopyRef> refs;
    refs.reserve(static_cast<size_t>(n_refs));
    for (Py_ssize_t r = 0; r < n_refs; ++r) {
      PyObject* ref_item = PySequence_GetItem(group, r);
      if (ref_item == nullptr) {
        Py_DECREF(group);
        Py_DECREF(seq);
        return false;
      }
      PyObject* fields = PySequence_Fast(
          ref_item,
          "ref must be (tensor_idx, page_size_bytes) or "
          "(tensor_idx, page_size_bytes, cpu_offset)");
      Py_DECREF(ref_item);
      if (fields == nullptr) {
        Py_DECREF(group);
        Py_DECREF(seq);
        return false;
      }
      const Py_ssize_t n_fields = PySequence_Size(fields);
      if (n_fields != 2 && n_fields != 3) {
        Py_DECREF(fields);
        Py_DECREF(group);
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError,
                        "ref must be (tensor_idx, page_size_bytes) or "
                        "(tensor_idx, page_size_bytes, cpu_offset)");
        return false;
      }
      PyObject* values[3] = {nullptr, nullptr, nullptr};
      bool ok = true;
      for (Py_ssize_t k = 0; k < n_fields; ++k) {
        values[k] = PySequence_GetItem(fields, k);
        if (values[k] == nullptr) {
          ok = false;
          break;
        }
      }
      Py_DECREF(fields);
      NativeCopyRef ref;
      if (ok) {
        ok = as_i64(values[0], ref.tensor_idx, "ref tensor_idx") &&
             as_i64(values[1], ref.page_size_bytes, "ref page_size_bytes");
      }
      if (ok && n_fields == 3) {
        ok = as_i64(values[2], ref.cpu_offset, "ref cpu_offset");
      }
      for (int k = 0; k < 3; ++k) {
        Py_XDECREF(values[k]);
      }
      if (!ok) {
        Py_DECREF(group);
        Py_DECREF(seq);
        return false;
      }
      refs.push_back(ref);
    }
    Py_DECREF(group);
    out.push_back(std::move(refs));
  }
  Py_DECREF(seq);
  return true;
}

// Parse `group_block_counts`: an int (single-group plans only) or a sequence
// of ints with one entry per group.  `None` (or nullptr) is accepted for
// single-group plans, where the block count is the number of chunk ids.
bool parse_block_counts(PyObject* obj, int64_t num_groups,
                        int64_t inferred_blocks,
                        std::vector<int64_t>& out) {
  if (obj == nullptr || obj == Py_None) {
    if (num_groups != 1) {
      PyErr_Format(PyExc_ValueError,
                   "group_block_counts is required for a %lld-group plan",
                   static_cast<long long>(num_groups));
      return false;
    }
    out.assign(1, inferred_blocks);
    return true;
  }
  if (PyIndex_Check(obj)) {
    if (num_groups != 1) {
      PyErr_SetString(PyExc_ValueError,
                      "group_block_counts must have one entry per group");
      return false;
    }
    int64_t blocks = 0;
    if (!as_i64(obj, blocks, "group_block_counts[0]")) {
      return false;
    }
    out.assign(1, blocks);
    return true;
  }
  PyObject* seq = PySequence_Fast(
      obj, "group_block_counts must be an int or a sequence of ints");
  if (seq == nullptr) {
    return false;
  }
  const Py_ssize_t n = PySequence_Size(seq);
  if (n != num_groups) {
    Py_DECREF(seq);
    PyErr_Format(PyExc_ValueError,
                 "group_block_counts has %lld entries, expected %lld",
                 static_cast<long long>(n), static_cast<long long>(num_groups));
    return false;
  }
  out.assign(static_cast<size_t>(n), 0);
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PySequence_GetItem(seq, i);
    if (item == nullptr) {
      Py_DECREF(seq);
      return false;
    }
    const bool ok = as_i64(item, out[static_cast<size_t>(i)],
                          "group_block_counts entry");
    Py_DECREF(item);
    if (!ok) {
      Py_DECREF(seq);
      return false;
    }
  }
  Py_DECREF(seq);
  return true;
}

bool read_chunk_ids(PyObject* obj, std::vector<int64_t>& out) {
  HeldBuffer buffer;
  if (!buffer.acquire(obj, PyBUF_C_CONTIGUOUS)) {
    if (!PyErr_ExceptionMatches(PyExc_TypeError)) {
      return false;
    }
    PyErr_Clear();
    PyObject* seq = PySequence_Fast(
        obj, "chunk_ids must be a buffer or a sequence of integers");
    if (seq == nullptr) {
      return false;
    }
    const Py_ssize_t n = PySequence_Size(seq);
    if (n < 0) {
      Py_DECREF(seq);
      return false;
    }
    out.resize(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
      PyObject* item = PySequence_GetItem(seq, i);
      if (item == nullptr) {
        Py_DECREF(seq);
        return false;
      }
      const bool ok =
          as_i64(item, out[static_cast<size_t>(i)], "chunk_ids entry");
      Py_DECREF(item);
      if (!ok) {
        Py_DECREF(seq);
        return false;
      }
    }
    Py_DECREF(seq);
    return true;
  }
  const Py_buffer& view = buffer.view;
  if (view.itemsize <= 0 || view.len % view.itemsize != 0) {
    PyErr_SetString(
        PyExc_ValueError,
        "chunk_ids buffer length is not a multiple of its itemsize");
    return false;
  }
  const Py_ssize_t n = view.len / view.itemsize;
  out.resize(static_cast<size_t>(n));
  switch (view.itemsize) {
    case 8:
      std::memcpy(out.data(), view.buf, static_cast<size_t>(view.len));
      break;
    case 4: {
      const auto* src = static_cast<const int32_t*>(view.buf);
      for (Py_ssize_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = src[i];
      break;
    }
    case 2: {
      const auto* src = static_cast<const int16_t*>(view.buf);
      for (Py_ssize_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = src[i];
      break;
    }
    case 1: {
      const auto* src = static_cast<const int8_t*>(view.buf);
      for (Py_ssize_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = src[i];
      break;
    }
    default:
      PyErr_SetString(
          PyExc_ValueError,
          "chunk_ids must be an integer buffer with 1, 2, 4 or 8-byte items");
      return false;
  }
  return true;
}

// gpu_ptrs input: either a C-contiguous 8-byte buffer (kept alive through
// `buffer`) or a Python sequence of ints (copied into `values`).
struct GpuPtrsInput {
  HeldBuffer buffer;
  std::vector<uint64_t> values;
  const uint64_t* data = nullptr;
  int64_t count = 0;

  bool read(PyObject* obj) {
    if (buffer.acquire(obj, PyBUF_C_CONTIGUOUS)) {
      const Py_buffer& view = buffer.view;
      if (view.itemsize != 8 || view.len % 8 != 0) {
        PyErr_SetString(
            PyExc_ValueError,
            "gpu_ptrs must be a C-contiguous array of 8-byte pointers");
        return false;
      }
      data = static_cast<const uint64_t*>(view.buf);
      count = static_cast<int64_t>(view.len / 8);
      return true;
    }
    if (!PyErr_ExceptionMatches(PyExc_TypeError)) {
      return false;
    }
    PyErr_Clear();
    PyObject* seq = PySequence_Fast(
        obj, "gpu_ptrs must be a buffer or a sequence of integers");
    if (seq == nullptr) {
      return false;
    }
    const Py_ssize_t n = PySequence_Size(seq);
    if (n < 0) {
      Py_DECREF(seq);
      return false;
    }
    values.resize(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
      PyObject* item = PySequence_GetItem(seq, i);
      if (item == nullptr) {
        Py_DECREF(seq);
        return false;
      }
      const bool ok = as_u64(item, values[static_cast<size_t>(i)], "gpu_ptrs");
      Py_DECREF(item);
      if (!ok) {
        Py_DECREF(seq);
        return false;
      }
    }
    Py_DECREF(seq);
    data = values.data();
    count = static_cast<int64_t>(values.size());
    return true;
  }
};

bool read_out_buffer(PyObject* obj, HeldBuffer& buffer, int64_t& count,
                     const char* what) {
  if (!buffer.acquire(obj, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
    return false;
  }
  const Py_buffer& view = buffer.view;
  if (view.itemsize != 8 || view.len % 8 != 0) {
    PyErr_Format(PyExc_ValueError,
                 "%s must be a writable C-contiguous array of 8-byte items",
                 what);
    return false;
  }
  count = static_cast<int64_t>(view.len / 8);
  return true;
}

NativeCopyPlan* get_plan(PyObject* self) {
  auto* obj = reinterpret_cast<PlanObject*>(self);
  if (obj->plan == nullptr) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "NativeCopyPlan is not initialized (__init__ did not finish)");
    return nullptr;
  }
  return obj->plan;
}

PyObject* make_numpy_array(const char* dtype_name, int64_t length) {
  PyObject* np = PyImport_ImportModule("numpy");
  if (np == nullptr) {
    return nullptr;
  }
  PyObject* dtype = PyObject_GetAttrString(np, dtype_name);
  PyObject* empty = PyObject_GetAttrString(np, "empty");
  Py_DECREF(np);
  if (dtype == nullptr || empty == nullptr) {
    Py_XDECREF(dtype);
    Py_XDECREF(empty);
    return nullptr;
  }
  PyObject* n = PyLong_FromLongLong(length);
  if (n == nullptr) {
    Py_DECREF(dtype);
    Py_DECREF(empty);
    return nullptr;
  }
  PyObject* array = PyObject_CallFunctionObjArgs(empty, n, dtype, nullptr);
  Py_DECREF(n);
  Py_DECREF(dtype);
  Py_DECREF(empty);
  return array;
}

PyObject* slice_to_length(PyObject* array, int64_t length) {
  PyObject* start = PyLong_FromLongLong(0);
  PyObject* stop = PyLong_FromLongLong(length);
  if (start == nullptr || stop == nullptr) {
    Py_XDECREF(start);
    Py_XDECREF(stop);
    return nullptr;
  }
  PyObject* slice = PySlice_New(start, stop, nullptr);
  Py_DECREF(start);
  Py_DECREF(stop);
  if (slice == nullptr) {
    return nullptr;
  }
  PyObject* out = PyObject_GetItem(array, slice);
  Py_DECREF(slice);
  return out;
}

// ---------------------------------------------------------------------------
// Type implementation
// ---------------------------------------------------------------------------

int plan_init(PyObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {"rows", "groups", "blocks_per_chunk", nullptr};
  PyObject* rows_obj = nullptr;
  PyObject* groups_obj = nullptr;
  PyObject* bpc_obj = nullptr;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|O:NativeCopyPlan",
                                   const_cast<char**>(kwlist), &rows_obj,
                                   &groups_obj, &bpc_obj)) {
    return -1;
  }
  auto* obj = reinterpret_cast<PlanObject*>(self);
  if (obj->plan != nullptr) {
    PyErr_SetString(PyExc_RuntimeError,
                    "NativeCopyPlan is already initialized");
    return -1;
  }
  int64_t blocks_per_chunk = 1;
  if (bpc_obj != nullptr &&
      !as_i64(bpc_obj, blocks_per_chunk, "blocks_per_chunk")) {
    return -1;
  }
  std::vector<NativeCopyRows> rows;
  if (!parse_rows(rows_obj, rows)) {
    return -1;
  }
  std::vector<std::vector<NativeCopyRef>> groups;
  if (!parse_groups(groups_obj, groups)) {
    return -1;
  }
  try {
    obj->plan = new NativeCopyPlan(std::move(rows), std::move(groups),
                                   blocks_per_chunk);
  } catch (const std::exception& exc) {
    set_copy_error(exc);
    return -1;
  }
  return 0;
}

void plan_dealloc(PyObject* self) {
  auto* obj = reinterpret_cast<PlanObject*>(self);
  delete obj->plan;
  obj->plan = nullptr;
  // Non-GC heap type with the default object allocator.
  PyObject_Free(self);
}

PyObject* plan_num_groups(PyObject* self, void* /*closure*/) {
  const NativeCopyPlan* plan = get_plan(self);
  return plan == nullptr ? nullptr : PyLong_FromLongLong(plan->num_groups());
}

PyObject* plan_num_refs(PyObject* self, void* /*closure*/) {
  const NativeCopyPlan* plan = get_plan(self);
  return plan == nullptr ? nullptr : PyLong_FromLongLong(plan->num_refs());
}

PyObject* plan_num_tensors(PyObject* self, void* /*closure*/) {
  const NativeCopyPlan* plan = get_plan(self);
  return plan == nullptr ? nullptr : PyLong_FromLongLong(plan->num_tensors());
}

PyObject* plan_blocks_per_chunk(PyObject* self, void* /*closure*/) {
  const NativeCopyPlan* plan = get_plan(self);
  return plan == nullptr ? nullptr
                         : PyLong_FromLongLong(plan->blocks_per_chunk());
}

PyObject* plan_max_copy_ops(PyObject* self, PyObject* arg) {
  const NativeCopyPlan* plan = get_plan(self);
  if (plan == nullptr) {
    return nullptr;
  }
  std::vector<int64_t> counts;
  if (!parse_block_counts(arg, plan->num_groups(), 0, counts)) {
    return nullptr;
  }
  try {
    return PyLong_FromLongLong(plan->max_copy_ops(counts));
  } catch (const std::exception& exc) {
    set_copy_error(exc);
    return nullptr;
  }
}

// Shared implementation of fill() and build_store()/build_load().
// `allocate`: true -> allocate numpy arrays and return (src, dst, sizes);
// false -> fill the caller's arrays and return (num_ops, num_bytes).
PyObject* plan_transfer(PyObject* self, PyObject* args, PyObject* kwds,
                        bool store, bool allocate) {
  const NativeCopyPlan* plan = get_plan(self);
  if (plan == nullptr) {
    return nullptr;
  }
  PyObject* gpu_obj = nullptr;
  PyObject* chunk_obj = nullptr;
  PyObject* counts_obj = Py_None;
  PyObject* src_obj = nullptr;
  PyObject* dst_obj = nullptr;
  PyObject* sizes_obj = nullptr;
  int store_flag = 0;
  int coalesce = 1;
  bool parsed = false;
  if (allocate) {
    static const char* kwlist[] = {"gpu_ptrs", "chunk_ids",
                                   "group_block_counts", "coalesce", nullptr};
    parsed = PyArg_ParseTupleAndKeywords(
        args, kwds, "OO|Op:NativeCopyPlan", const_cast<char**>(kwlist),
        &gpu_obj, &chunk_obj, &counts_obj, &coalesce);
  } else {
    static const char* kwlist[] = {
        "gpu_ptrs", "chunk_ids", "group_block_counts", "store",
        "src",       "dst",       "sizes",              "coalesce", nullptr};
    parsed = PyArg_ParseTupleAndKeywords(
        args, kwds, "OOOpOOO|p:fill", const_cast<char**>(kwlist), &gpu_obj,
        &chunk_obj, &counts_obj, &store_flag, &src_obj, &dst_obj, &sizes_obj,
        &coalesce);
  }
  if (!parsed) {
    return nullptr;
  }
  const bool device_to_cpu = allocate ? store : (store_flag != 0);

  GpuPtrsInput gpu_input;
  if (!gpu_input.read(gpu_obj)) {
    return nullptr;
  }
  std::vector<int64_t> chunk_ids;
  if (!read_chunk_ids(chunk_obj, chunk_ids)) {
    return nullptr;
  }
  std::vector<int64_t> counts;
  if (!parse_block_counts(counts_obj, plan->num_groups(),
                          static_cast<int64_t>(chunk_ids.size()), counts)) {
    return nullptr;
  }

  HeldBuffer src_buffer;
  HeldBuffer dst_buffer;
  HeldBuffer sizes_buffer;
  int64_t capacity = 0;
  uint64_t* src_ptr = nullptr;
  uint64_t* dst_ptr = nullptr;
  int64_t* sizes_ptr = nullptr;
  PyObject* src_array = nullptr;
  PyObject* dst_array = nullptr;
  PyObject* sizes_array = nullptr;

  if (allocate) {
    try {
      capacity = plan->max_copy_ops(counts);
    } catch (const std::exception& exc) {
      set_copy_error(exc);
      return nullptr;
    }
    src_array = make_numpy_array("uint64", capacity);
    dst_array = make_numpy_array("uint64", capacity);
    sizes_array = make_numpy_array("int64", capacity);
    if (src_array == nullptr || dst_array == nullptr ||
        sizes_array == nullptr) {
      Py_XDECREF(src_array);
      Py_XDECREF(dst_array);
      Py_XDECREF(sizes_array);
      return nullptr;
    }
    int64_t n = 0;
    bool ok = read_out_buffer(src_array, src_buffer, n, "src") &&
              read_out_buffer(dst_array, dst_buffer, n, "dst") &&
              read_out_buffer(sizes_array, sizes_buffer, n, "sizes");
    if (!ok) {
      Py_DECREF(src_array);
      Py_DECREF(dst_array);
      Py_DECREF(sizes_array);
      return nullptr;
    }
    if (src_buffer.view.len != dst_buffer.view.len ||
        src_buffer.view.len != sizes_buffer.view.len) {
      Py_DECREF(src_array);
      Py_DECREF(dst_array);
      Py_DECREF(sizes_array);
      PyErr_SetString(PyExc_RuntimeError, "descriptor arrays differ in length");
      return nullptr;
    }
    src_ptr = static_cast<uint64_t*>(src_buffer.view.buf);
    dst_ptr = static_cast<uint64_t*>(dst_buffer.view.buf);
    sizes_ptr = static_cast<int64_t*>(sizes_buffer.view.buf);
  } else {
    int64_t n_src = 0;
    int64_t n_dst = 0;
    int64_t n_sizes = 0;
    if (!read_out_buffer(src_obj, src_buffer, n_src, "src") ||
        !read_out_buffer(dst_obj, dst_buffer, n_dst, "dst") ||
        !read_out_buffer(sizes_obj, sizes_buffer, n_sizes, "sizes")) {
      return nullptr;
    }
    if (n_src != n_dst || n_src != n_sizes) {
      PyErr_SetString(PyExc_ValueError,
                      "src, dst and sizes must have the same length");
      return nullptr;
    }
    capacity = n_src;
    src_ptr = static_cast<uint64_t*>(src_buffer.view.buf);
    dst_ptr = static_cast<uint64_t*>(dst_buffer.view.buf);
    sizes_ptr = static_cast<int64_t*>(sizes_buffer.view.buf);
  }

  std::pair<int64_t, int64_t> filled;
  try {
    filled = plan->fill(
        gpu_input.data, gpu_input.count,
        chunk_ids.data(), static_cast<int64_t>(chunk_ids.size()), counts.data(),
        static_cast<int64_t>(counts.size()), device_to_cpu, coalesce != 0,
        src_ptr, dst_ptr, sizes_ptr, capacity);
  } catch (const std::exception& exc) {
    Py_XDECREF(src_array);
    Py_XDECREF(dst_array);
    Py_XDECREF(sizes_array);
    set_copy_error(exc);
    return nullptr;
  }

  if (!allocate) {
    PyObject* num_ops = PyLong_FromLongLong(filled.first);
    PyObject* num_bytes = PyLong_FromLongLong(filled.second);
    if (num_ops == nullptr || num_bytes == nullptr) {
      Py_XDECREF(num_ops);
      Py_XDECREF(num_bytes);
      return nullptr;
    }
    PyObject* result = PyTuple_Pack(2, num_ops, num_bytes);
    Py_DECREF(num_ops);
    Py_DECREF(num_bytes);
    return result;
  }

  PyObject* src_view = slice_to_length(src_array, filled.first);
  PyObject* dst_view = slice_to_length(dst_array, filled.first);
  PyObject* sizes_view = slice_to_length(sizes_array, filled.first);
  Py_DECREF(src_array);
  Py_DECREF(dst_array);
  Py_DECREF(sizes_array);
  if (src_view == nullptr || dst_view == nullptr || sizes_view == nullptr) {
    Py_XDECREF(src_view);
    Py_XDECREF(dst_view);
    Py_XDECREF(sizes_view);
    return nullptr;
  }
  PyObject* result = PyTuple_Pack(3, src_view, dst_view, sizes_view);
  Py_DECREF(src_view);
  Py_DECREF(dst_view);
  Py_DECREF(sizes_view);
  return result;
}

PyObject* plan_fill(PyObject* self, PyObject* args, PyObject* kwds) {
  return plan_transfer(self, args, kwds, false, false);
}

PyObject* plan_build_store(PyObject* self, PyObject* args, PyObject* kwds) {
  return plan_transfer(self, args, kwds, true, true);
}

PyObject* plan_build_load(PyObject* self, PyObject* args, PyObject* kwds) {
  return plan_transfer(self, args, kwds, false, true);
}

PyMethodDef plan_methods[] = {
    {"fill", reinterpret_cast<PyCFunction>(plan_fill),
     METH_VARARGS | METH_KEYWORDS,
     "fill(gpu_ptrs, chunk_ids, group_block_counts, store, src, dst, sizes, *, "
     "coalesce=True) -> (num_ops, num_bytes)\n\n"
     "Fill preallocated descriptor arrays for one transfer. `store=True` emits "
     "GPU->CPU (device_to_cpu) descriptors, `store=False` CPU->GPU."},
    {"build_store", reinterpret_cast<PyCFunction>(plan_build_store),
     METH_VARARGS | METH_KEYWORDS,
     "build_store(gpu_ptrs, chunk_ids, group_block_counts=None, *, "
     "coalesce=True) -> (src, dst, sizes)\n\n"
     "Allocate numpy descriptor arrays for a GPU->CPU store."},
    {"build_load", reinterpret_cast<PyCFunction>(plan_build_load),
     METH_VARARGS | METH_KEYWORDS,
     "build_load(gpu_ptrs, chunk_ids, group_block_counts=None, *, "
     "coalesce=True) -> (src, dst, sizes)\n\n"
     "Allocate numpy descriptor arrays for a CPU->GPU load."},
    {"max_copy_ops", plan_max_copy_ops, METH_O,
     "max_copy_ops(group_block_counts) -> int\n\n"
     "Upper bound (exact without coalescing) on the descriptors of one "
     "transfer."},
    {nullptr, nullptr, 0, nullptr},
};

PyGetSetDef plan_getset[] = {
    {"num_groups", plan_num_groups, nullptr, "Number of KV cache groups.",
     nullptr},
    {"num_refs", plan_num_refs, nullptr,
     "Total number of layer data refs across all groups.", nullptr},
    {"num_layers", plan_num_refs, nullptr,
     "Alias of num_refs: one layer data ref per layer in the direct layout.",
     nullptr},
    {"num_tensors", plan_num_tensors, nullptr,
     "Number of CPU KV tensors in the row table.", nullptr},
    {"blocks_per_chunk", plan_blocks_per_chunk, nullptr,
     "Device blocks per CPU chunk (always 1).", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyType_Slot plan_slots[] = {
    {Py_tp_new, reinterpret_cast<void*>(PyType_GenericNew)},
    {Py_tp_init, reinterpret_cast<void*>(plan_init)},
    {Py_tp_dealloc, reinterpret_cast<void*>(plan_dealloc)},
    {Py_tp_methods, reinterpret_cast<void*>(plan_methods)},
    {Py_tp_getset, reinterpret_cast<void*>(plan_getset)},
    {Py_tp_doc,
     const_cast<char*>(
         "NativeCopyPlan(rows, groups, blocks_per_chunk=1)\n\n"
         "Cross-layer copy plan for the direct (worker-private) KV offloading "
         "layout, built once from the actual page mapping.\n\n"
         "rows: per CPU tensor idx a (base, stride, size, num_rows) tuple: row "
         "c starts at base + c * stride and holds `size` bytes.\n"
         "groups: per KV cache group a sequence of (tensor_idx, "
         "page_size_bytes[, cpu_offset=0]) refs in DevicePointers.ptrs order; "
         "a ref copies page_size_bytes at cpu_offset of its tensor row.\n"
         "blocks_per_chunk must be 1 (one GPU block per CPU chunk).\n\n"
         "build_store(gpu_ptrs, chunk_ids, group_block_counts=None) -> (src, "
         "dst, sizes) for device->CPU, build_load(...) for CPU->device; "
         "fill(...) writes into preallocated arrays and returns (num_ops, "
         "num_bytes). Descriptors are emitted block-major and consecutive "
         "descriptors merge only when both src and dst stay contiguous. "
         "group_block_counts may be None for a single-group plan, where the "
         "block count is len(chunk_ids). gpu_ptrs and chunk_ids are flat "
         "buffers: one device pointer per (group, ref, block) and one CPU "
         "chunk id per block.")},
    {0, nullptr},
};

PyType_Spec plan_spec = {
    "fs_io_C.NativeCopyPlan",
    sizeof(PlanObject),
    0,
    Py_TPFLAGS_DEFAULT,
    plan_slots,
};

}  // namespace

int native_kv_copy_init_module(PyObject* module) {
  PyObject* type = PyType_FromSpec(&plan_spec);
  if (type == nullptr) {
    return -1;
  }
  if (PyModule_AddObjectRef(module, "NativeCopyPlan", type) < 0) {
    Py_DECREF(type);
    return -1;
  }
  Py_DECREF(type);
  return 0;
}
