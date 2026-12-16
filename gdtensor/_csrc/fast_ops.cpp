// C++17 CPython C-API accelerator for gdtensor & gdtensor_conn.
// Zero third-party or NumPy header dependencies: uses only <Python.h>
// (standard CPython 3.12+ C API + buffer protocol).

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Global type/string registry (initialized once via bind_types)
// ---------------------------------------------------------------------------

struct Registry {
    bool initialized = false;

    // Registered class pointers (borrowed; kept alive via module dicts)
    PyObject* Box = nullptr;
    PyObject* ConstantOne = nullptr;
    PyObject* TensorCount = nullptr;
    PyObject* WorldSize = nullptr;

    PyObject* ArrangedMesh = nullptr;
    PyObject* LiteralMesh = nullptr;
    PyObject* ReshapedMesh = nullptr;
    PyObject* PermutedMesh = nullptr;
    PyObject* SlicedMesh = nullptr;
    PyObject* Slice = nullptr;
    PyObject* SlotOuterProductMesh = nullptr;

    PyObject* DisjointStorageMeshList = nullptr;
    PyObject* TensorComponentPos = nullptr;
    PyObject* PhysicalLayoutTable = nullptr;

    PyObject* GlobalTensorMeta = nullptr;
    PyObject* NaiveDTensor = nullptr;
    PyObject* ReshapedDTensor = nullptr;
    PyObject* NamedDTensor = nullptr;
    PyObject* DTensorTable = nullptr;

    PyObject* Shard = nullptr;
    PyObject* Replicate = nullptr;
    PyObject* Partial = nullptr;
    PyObject* Ok = nullptr;
    PyObject* Err = nullptr;

    PyObject* ComputeDTensorsView = nullptr;
    PyObject* StorageDTensorsView = nullptr;
    PyObject* CacheDTensorsView = nullptr;
    PyObject* RangeFromComputeView = nullptr;
    PyObject* RangeFromStorageView = nullptr;
    PyObject* DTensorsViewMapCore = nullptr;

    // Helpers & constructors
    PyObject* FailCls = nullptr;
    PyObject* ConstraintViolationErrorCls = nullptr;
    PyObject* InvalidArgumentErrorCls = nullptr;
    PyObject* NotFoundErrorCls = nullptr;
    PyObject* BoxStridedCls = nullptr;
    PyObject* OwnershipCls = nullptr;

    PyObject* ConnFailCls = nullptr;
    PyObject* ConnInvalidArgumentErrorCls = nullptr;
    PyObject* ConnNotFoundErrorCls = nullptr;

    PyObject* np_ndarray = nullptr;
    PyObject* np_int64 = nullptr;
    PyObject* empty_iv = nullptr;
    PyObject* ok_none = nullptr;

    // All Error types & data types allowed by constraints._DATA_TYPES
    std::unordered_set<PyObject*> data_types;
    std::unordered_set<PyObject*> error_types;
    // Extra constraint-checked hooks fallback dict: type ptr -> python hook
    std::unordered_map<PyObject*, PyObject*> py_extra_hooks;
    // Per-dataclass field name tuples for recursion & Snapshot
    std::unordered_map<PyObject*, std::vector<PyObject*>> dc_fields;
    // Default unbound check_constraints function on each class
    std::unordered_map<PyObject*, PyObject*> default_cc_fns;
    // Tag classes in gdtensor.tag & installed C tp_hash validators
    std::unordered_set<PyObject*> tag_types;
    std::unordered_map<PyObject*, hashfunc> installed_tp_hash;

    // Additional interned keys
    PyObject* k_lo = nullptr;
    PyObject* k_hi = nullptr;
    PyObject* k_box = nullptr;
    PyObject* k_intervals_cache = nullptr;
    PyObject* k_pos = nullptr;
    PyObject* k_tensor_order = nullptr;
    PyObject* k_ownership = nullptr;
    PyObject* k_contiguous_payload_offset = nullptr;
    PyObject* k_nbytes = nullptr;
    PyObject* k_global_tensor_offset = nullptr;
    PyObject* k_file_path = nullptr;
    PyObject* k_leader = nullptr;
    PyObject* k_slots = nullptr;
    PyObject* k_starts = nullptr;
    PyObject* k_path = nullptr;
    PyObject* k_payload_size_cache = nullptr;

    // Interned attribute names
    PyObject* k_tensor_id = nullptr;
    PyObject* k_rank = nullptr;
    PyObject* k_global_tensor_id = nullptr;
    PyObject* k_global_tensor_meta = nullptr;
    PyObject* k_global_shape = nullptr;
    PyObject* k_dtype = nullptr;
    PyObject* k_itemsize = nullptr;
    PyObject* k_placements = nullptr;
    PyObject* k_mesh = nullptr;
    PyObject* k_d_tensor = nullptr;
    PyObject* k_underlying_d_tensor = nullptr;
    PyObject* k_shape = nullptr;
    PyObject* k_named_d_tensors = nullptr;
    PyObject* k_tensor_ids = nullptr;
    PyObject* k_tensor_entries = nullptr;
    PyObject* k_file_paths = nullptr;
    PyObject* k_container_format = nullptr;
    PyObject* k_disjoint_storage_mesh_list = nullptr;
    PyObject* k_tensor_slots = nullptr;
    PyObject* k_content_slots = nullptr;
    PyObject* k_underlying_mesh = nullptr;
    PyObject* k_slices = nullptr;
    PyObject* k_start = nullptr;
    PyObject* k_stop = nullptr;
    PyObject* k_step = nullptr;
    PyObject* k_permutation = nullptr;
    PyObject* k_size = nullptr;
    PyObject* k_ranks = nullptr;
    PyObject* k_max = nullptr;
    PyObject* k_value = nullptr;
    PyObject* k_axis = nullptr;
    PyObject* k_d_tensor_table = nullptr;
    PyObject* k_data_accessor = nullptr;
    PyObject* k_physical_layout = nullptr;
    PyObject* k_begin_save = nullptr;
    PyObject* k_begin_load = nullptr;
    PyObject* k_check_constraints = nullptr;
    PyObject* k_alias = nullptr;
    PyObject* k_msg = nullptr;
    PyObject* k_torch_d_tensor = nullptr;
};

static Registry G;

static PyObject* intern(const char* s) { return PyUnicode_InternFromString(s); }

static inline bool is_exact(PyObject* obj, PyObject* cls) {
    return cls != nullptr && (PyObject*)Py_TYPE(obj) == cls;
}

static inline PyObject* get_attr_fast(PyObject* obj, PyObject* attr_name) {
    return PyObject_GetAttr(obj, attr_name);
}

// Attribute lookup safe on Python 3.12+ managed dicts (tp_dictoffset can be < 0)
static inline PyObject* get_dc_attr(PyObject* obj, PyObject* attr_name) {
    return PyObject_GetAttr(obj, attr_name);
}

// ---------------------------------------------------------------------------
// Error raising helpers (Fail(InvalidArgumentError / NotFoundError) & Err(...))
// ---------------------------------------------------------------------------

static void raise_fail_arg_ex(const char* arg_name, const std::string& msg, bool conn) {
    PyObject* fail_cls = (conn && G.ConnFailCls) ? G.ConnFailCls : G.FailCls;
    PyObject* inv_cls = (conn && G.ConnInvalidArgumentErrorCls)
        ? G.ConnInvalidArgumentErrorCls : G.InvalidArgumentErrorCls;
    if (!fail_cls || !inv_cls) {
        PyErr_SetString(PyExc_ValueError, msg.c_str());
        return;
    }
    PyObject* py_arg = PyUnicode_FromString(arg_name);
    PyObject* py_msg = PyUnicode_FromStringAndSize(msg.data(), (Py_ssize_t)msg.size());
    if (!py_arg || !py_msg) {
        Py_XDECREF(py_arg);
        Py_XDECREF(py_msg);
        return;
    }
    PyObject* err_obj = PyObject_CallFunctionObjArgs(inv_cls, py_arg, py_msg, nullptr);
    Py_DECREF(py_arg);
    Py_DECREF(py_msg);
    if (!err_obj) return;
    PyObject* fail_exc = PyObject_CallFunctionObjArgs(fail_cls, err_obj, nullptr);
    Py_DECREF(err_obj);
    if (!fail_exc) return;
    PyErr_SetObject(fail_cls, fail_exc);
    Py_DECREF(fail_exc);
}

static inline void raise_fail_arg(const char* arg_name, const std::string& msg) {
    raise_fail_arg_ex(arg_name, msg, false);
}

static void raise_fail_not_found_ex(const char* key_name, PyObject* key_obj,
                                    const std::string& msg, bool conn) {
    PyObject* fail_cls = (conn && G.ConnFailCls) ? G.ConnFailCls : G.FailCls;
    PyObject* nf_cls = (conn && G.ConnNotFoundErrorCls)
        ? G.ConnNotFoundErrorCls : G.NotFoundErrorCls;
    if (!fail_cls || !nf_cls) {
        PyErr_SetString(PyExc_KeyError, msg.c_str());
        return;
    }
    PyObject* py_kn = PyUnicode_FromString(key_name);
    PyObject* py_msg = PyUnicode_FromStringAndSize(msg.data(), (Py_ssize_t)msg.size());
    PyObject* py_key = conn ? PyObject_Str(key_obj) : key_obj;
    if (!conn) Py_INCREF(py_key);
    if (!py_kn || !py_msg || !py_key) {
        Py_XDECREF(py_kn);
        Py_XDECREF(py_msg);
        Py_XDECREF(py_key);
        return;
    }
    PyObject* err_obj = PyObject_CallFunctionObjArgs(nf_cls, py_kn, py_key, py_msg, nullptr);
    Py_DECREF(py_kn);
    Py_DECREF(py_key);
    Py_DECREF(py_msg);
    if (!err_obj) return;
    PyObject* fail_exc = PyObject_CallFunctionObjArgs(fail_cls, err_obj, nullptr);
    Py_DECREF(err_obj);
    if (!fail_exc) return;
    PyErr_SetObject(fail_cls, fail_exc);
    Py_DECREF(fail_exc);
}

static inline void raise_fail_not_found(const char* key_name, PyObject* key_obj, const std::string& msg) {
    raise_fail_not_found_ex(key_name, key_obj, msg, false);
}

static PyObject* make_constraint_err(PyObject* obj, const char* constraint_name, const std::string& msg) {
    PyObject* tname = PyUnicode_FromString(Py_TYPE(obj)->tp_name);
    PyObject* cname = PyUnicode_FromString(constraint_name);
    PyObject* mobj = PyUnicode_FromStringAndSize(msg.data(), (Py_ssize_t)msg.size());
    if (!tname || !cname || !mobj) {
        Py_XDECREF(tname);
        Py_XDECREF(cname);
        Py_XDECREF(mobj);
        return nullptr;
    }
    PyObject* cve = PyObject_CallFunctionObjArgs(G.ConstraintViolationErrorCls, tname, cname, mobj, nullptr);
    Py_DECREF(tname);
    Py_DECREF(cname);
    Py_DECREF(mobj);
    if (!cve) return nullptr;
    PyObject* res = PyObject_CallFunctionObjArgs(G.Err, cve, nullptr);
    Py_DECREF(cve);
    return res;
}

static std::string repr_str(PyObject* obj) {
    PyObject* r = PyObject_Repr(obj);
    if (!r) {
        PyErr_Clear();
        return "<unrepr>";
    }
    const char* s = PyUnicode_AsUTF8(r);
    std::string out = s ? s : "";
    Py_DECREF(r);
    return out;
}

static std::string utf8_str(PyObject* obj) {
    Py_ssize_t sz = 0;
    const char* p = PyUnicode_AsUTF8AndSize(obj, &sz);
    return p ? std::string(p, (size_t)sz) : std::string();
}

// Extract strict Python int (rejects bool like Python's type(x) is int or strict check)
static inline bool as_int64(PyObject* obj, int64_t& out) {
    if (!PyLong_Check(obj)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = (int64_t)v;
    return true;
}

static inline bool as_int64_strict(PyObject* obj, int64_t& out) {
    if (PyBool_Check(obj)) return false;
    return as_int64(obj, out);
}

static inline bool as_int64_coerce(PyObject* obj, int64_t& out) {
    if (as_int64(obj, out)) return true;
    PyObject* num = PyNumber_Long(obj);
    if (!num) {
        PyErr_Clear();
        return false;
    }
    bool ok = as_int64(num, out);
    Py_DECREF(num);
    return ok;
}

// ---------------------------------------------------------------------------
// 1. Fast field_hash & TensorComponentPos.__hash__
// ---------------------------------------------------------------------------

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Forward declarations for recursive pure-C++ hashing
static bool hash_frozen_value(PyObject* v, int depth, std::unordered_map<PyObject*, uint64_t>& memo, uint64_t& out_hash);

static bool hash_dc_fields_cpp(PyObject* obj, const std::vector<PyObject*>& fields, int depth,
                               std::unordered_map<PyObject*, uint64_t>& memo, Py_hash_t& out_hash) {
    Py_hash_t type_h = PyObject_Hash((PyObject*)Py_TYPE(obj));
    if (type_h == -1 && PyErr_Occurred()) return false;
    uint64_t acc = (uint64_t)type_h;
    for (size_t i = 0; i < fields.size(); ++i) {
        PyObject* fval = PyObject_GetAttr(obj, fields[i]);
        if (!fval) return false;
        uint64_t fh = 0;
        bool ok = hash_frozen_value(fval, depth + 1, memo, fh);
        Py_DECREF(fval);
        if (!ok) return false;
        acc = splitmix64(acc ^ fh) + (uint64_t)i;
    }
    Py_hash_t res = (Py_hash_t)acc;
    if (res == -1) res = -2;
    out_hash = res;
    return true;
}

static bool hash_frozen_value(PyObject* v, int depth, std::unordered_map<PyObject*, uint64_t>& memo, uint64_t& out_hash) {
    if (depth > 32) {
        PyErr_SetString(PyExc_RecursionError, "maximum recursion depth exceeded in field_hash");
        return false;
    }
    if (PyList_Check(v) || PyTuple_Check(v)) {
        Py_ssize_t n = PyList_Check(v) ? PyList_GET_SIZE(v) : PyTuple_GET_SIZE(v);
        PyObject** items = PyList_Check(v) ? ((PyListObject*)v)->ob_item : nullptr;
        uint64_t acc = 0x345678ULL ^ (uint64_t)n;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = items ? items[i] : PyTuple_GET_ITEM(v, i);
            uint64_t eh = 0;
            if (!hash_frozen_value(item, depth + 1, memo, eh)) return false;
            acc = splitmix64(acc ^ eh) + eh + 0x9e3779b97f4a7c15ULL;
        }
        out_hash = acc;
        return true;
    }
    if (PyDict_Check(v)) {
        uint64_t acc = 0x517cc1b727220a95ULL;
        PyObject* key = nullptr;
        PyObject* val = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(v, &pos, &key, &val)) {
            uint64_t hk = 0, hv = 0;
            if (!hash_frozen_value(key, depth + 1, memo, hk)) return false;
            if (!hash_frozen_value(val, depth + 1, memo, hv)) return false;
            acc ^= splitmix64(hk ^ splitmix64(hv));
        }
        out_hash = acc ^ ((uint64_t)PyDict_GET_SIZE(v) * 0x9e3779b185ebca87ULL);
        return true;
    }
    PyTypeObject* tp = Py_TYPE(v);
    if (tp == &PyUnicode_Type || tp == &PyLong_Type || tp == &PyBool_Type ||
        tp == &PyBytes_Type || tp == &PyFloat_Type || tp == Py_TYPE(Py_None)) {
        Py_hash_t h = PyObject_Hash(v);
        if (h == -1 && PyErr_Occurred()) return false;
        out_hash = (uint64_t)h;
        return true;
    }
    auto hit_inst = G.installed_tp_hash.find((PyObject*)tp);
    if (hit_inst != G.installed_tp_hash.end() && tp->tp_hash == hit_inst->second) {
        auto mit = memo.find(v);
        if (mit != memo.end()) {
            out_hash = mit->second;
            return true;
        }
        Py_hash_t ch = -1;
        if ((PyObject*)tp == G.TensorComponentPos) {
            ch = tp->tp_hash(v);
            if (ch == -1 && PyErr_Occurred()) return false;
        } else if (G.tag_types.count((PyObject*)tp)) {
            // Exact Box.__hash__: hash((type(self), self.value)) in C++
            PyObject* val = PyObject_GetAttr(v, G.k_value);
            if (!val) return false;
            PyObject* tup = PyTuple_New(2);
            if (!tup) { Py_DECREF(val); return false; }
            Py_INCREF((PyObject*)tp);
            PyTuple_SET_ITEM(tup, 0, (PyObject*)tp);
            PyTuple_SET_ITEM(tup, 1, val);
            ch = PyObject_Hash(tup);
            Py_DECREF(tup);
            if (ch == -1 && PyErr_Occurred()) return false;
        } else {
            auto fit = G.dc_fields.find((PyObject*)tp);
            if (fit == G.dc_fields.end()) {
                ch = PyObject_Hash(v);
                if (ch == -1 && PyErr_Occurred()) return false;
            } else if (!hash_dc_fields_cpp(v, fit->second, depth, memo, ch)) {
                return false;
            }
        }
        out_hash = (uint64_t)ch;
        memo.emplace(v, out_hash);
        return true;
    }
    Py_hash_t h = PyObject_Hash(v);
    if (h == -1 && PyErr_Occurred()) return false;
    out_hash = (uint64_t)h;
    return true;
}

static Py_hash_t finalize_py_hash(uint64_t h) {
    Py_hash_t res = (Py_hash_t)h;
    if (res == -1) res = -2;
    return res;
}

static Py_hash_t cpp_pos_tp_hash(PyObject* obj) {
    PyObject* tid = get_dc_attr(obj, G.k_tensor_id);
    if (!tid) return -1;
    PyObject* rank = get_dc_attr(obj, G.k_rank);
    if (!rank) {
        Py_DECREF(tid);
        return -1;
    }
    Py_hash_t ht = PyObject_Hash(tid);
    Py_DECREF(tid);
    if (ht == -1 && PyErr_Occurred()) {
        Py_DECREF(rank);
        return -1;
    }
    Py_hash_t hr = PyObject_Hash(rank);
    Py_DECREF(rank);
    if (hr == -1 && PyErr_Occurred()) return -1;

    uint64_t acc = (uint64_t)PyObject_Hash((PyObject*)Py_TYPE(obj));
    acc = splitmix64(acc ^ (uint64_t)ht);
    acc = splitmix64(acc ^ (uint64_t)hr);
    return finalize_py_hash(acc);
}

static Py_hash_t cpp_dc_tp_hash(PyObject* obj) {
    auto fit = G.dc_fields.find((PyObject*)Py_TYPE(obj));
    if (fit == G.dc_fields.end()) return -1;
    std::unordered_map<PyObject*, uint64_t> memo;
    Py_hash_t res = -1;
    if (!hash_dc_fields_cpp(obj, fit->second, 0, memo, res)) return -1;
    return res;
}

static PyObject* py_fast_pos_hash(PyObject* /*self*/, PyObject* obj) {
    Py_hash_t h = cpp_pos_tp_hash(obj);
    if (h == -1 && PyErr_Occurred()) return nullptr;
    return PyLong_FromSsize_t(h);
}

static PyObject* py_fast_field_hash(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyTuple_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError, "fast_field_hash(self, names_tuple)");
        return nullptr;
    }
    PyObject* obj = args[0];
    PyObject* names = args[1];
    Py_hash_t type_h = PyObject_Hash((PyObject*)Py_TYPE(obj));
    if (type_h == -1 && PyErr_Occurred()) return nullptr;
    uint64_t acc = (uint64_t)type_h;
    Py_ssize_t n = PyTuple_GET_SIZE(names);
    std::unordered_map<PyObject*, uint64_t> memo;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* fname = PyTuple_GET_ITEM(names, i);
        PyObject* fval = get_dc_attr(obj, fname);
        if (!fval) return nullptr;
        uint64_t fh = 0;
        bool ok = hash_frozen_value(fval, 0, memo, fh);
        Py_DECREF(fval);
        if (!ok) return nullptr;
        acc = splitmix64(acc ^ fh) + (uint64_t)i;
    }
    return PyLong_FromSsize_t(finalize_py_hash(acc));
}

// ---------------------------------------------------------------------------
// 2. O(N) Table Indexing & Validated O(1) Lookup
// ---------------------------------------------------------------------------

struct TableCacheEntry {
    PyObject* weak_table = nullptr;
    PyObject* table_ptr = nullptr;
    PyObject* list_ptr = nullptr;
    Py_ssize_t len = -1;
    PyObject* first_nd = nullptr;
    PyObject* mid_nd = nullptr;
    PyObject* last_nd = nullptr;
    PyObject* first_tid = nullptr;
    PyObject* mid_tid = nullptr;
    PyObject* last_tid = nullptr;
    PyObject* index_dict = nullptr;  // {tid: int}

    void clear() {
        Py_XDECREF(weak_table);
        Py_XDECREF(index_dict);
        Py_XDECREF(first_tid);
        Py_XDECREF(mid_tid);
        Py_XDECREF(last_tid);
        weak_table = nullptr;
        table_ptr = nullptr;
        list_ptr = nullptr;
        len = -1;
        first_nd = mid_nd = last_nd = nullptr;
        first_tid = mid_tid = last_tid = nullptr;
        index_dict = nullptr;
    }
};

static constexpr int TABLE_CACHE_SLOTS = 16;
static TableCacheEntry g_table_cache[TABLE_CACHE_SLOTS];
static int g_table_cache_next = 0;

static PyObject* build_index_dict_from_list(PyObject* list_obj) {
    if (!PyList_Check(list_obj)) {
        PyErr_SetString(PyExc_TypeError, "named_d_tensors must be a list");
        return nullptr;
    }
    Py_ssize_t n = PyList_GET_SIZE(list_obj);
    PyObject* dict = PyDict_New();
    if (!dict) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* nd = PyList_GET_ITEM(list_obj, i);
        PyObject* tid = get_dc_attr(nd, G.k_global_tensor_id);
        if (!tid) {
            Py_DECREF(dict);
            return nullptr;
        }
        int contains = PyDict_Contains(dict, tid);
        if (contains < 0) {
            Py_DECREF(tid);
            Py_DECREF(dict);
            return nullptr;
        }
        if (contains == 0) {
            PyObject* idx_obj = PyLong_FromSsize_t(i);
            if (!idx_obj) {
                Py_DECREF(tid);
                Py_DECREF(dict);
                return nullptr;
            }
            int rc = PyDict_SetItem(dict, tid, idx_obj);
            Py_DECREF(idx_obj);
            if (rc < 0) {
                Py_DECREF(tid);
                Py_DECREF(dict);
                return nullptr;
            }
        }
        Py_DECREF(tid);
    }
    return dict;
}

static PyObject* py_build_tensor_index(PyObject* /*self*/, PyObject* named_list) {
    return build_index_dict_from_list(named_list);
}

static PyObject* py_tensor_ids_of(PyObject* /*self*/, PyObject* named_list) {
    if (!PyList_Check(named_list)) {
        PyObject* seq = PySequence_Fast(named_list, "named_d_tensors must be a sequence");
        if (!seq) return nullptr;
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        PyObject* out = PyList_New(n);
        if (!out) {
            Py_DECREF(seq);
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* nd = PySequence_Fast_GET_ITEM(seq, i);
            PyObject* tid = get_dc_attr(nd, G.k_global_tensor_id);
            if (!tid) {
                Py_DECREF(out);
                Py_DECREF(seq);
                return nullptr;
            }
            PyList_SET_ITEM(out, i, tid);
        }
        Py_DECREF(seq);
        return out;
    }
    Py_ssize_t n = PyList_GET_SIZE(named_list);
    PyObject* out = PyList_New(n);
    if (!out) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* nd = PyList_GET_ITEM(named_list, i);
        PyObject* tid = get_dc_attr(nd, G.k_global_tensor_id);
        if (!tid) {
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, i, tid);
    }
    return out;
}

static bool sample_matches(PyObject* lst, Py_ssize_t n, TableCacheEntry& e) {
    if (n != e.len || lst != e.list_ptr) return false;
    if (n == 0) return true;
    PyObject* nd0 = PyList_GET_ITEM(lst, 0);
    PyObject* ndm = PyList_GET_ITEM(lst, n / 2);
    PyObject* ndl = PyList_GET_ITEM(lst, n - 1);
    if (nd0 != e.first_nd || ndm != e.mid_nd || ndl != e.last_nd) return false;
    auto tid_eq = [](PyObject* nd, PyObject* expected_tid) -> bool {
        PyObject* cur = get_dc_attr(nd, G.k_global_tensor_id);
        if (!cur) return false;
        bool eq = (cur == expected_tid) ||
                  (PyObject_RichCompareBool(cur, expected_tid, Py_EQ) == 1);
        Py_DECREF(cur);
        if (PyErr_Occurred()) PyErr_Clear();
        return eq;
    };
    return tid_eq(nd0, e.first_tid) &&
           (n <= 2 || tid_eq(ndm, e.mid_tid)) &&
           (n <= 1 || tid_eq(ndl, e.last_tid));
}

static void populate_table_cache(TableCacheEntry& e, PyObject* table, PyObject* lst, PyObject* dict) {
    e.clear();
    Py_ssize_t n = PyList_GET_SIZE(lst);
    e.weak_table = PyWeakref_NewRef(table, nullptr);
    if (!e.weak_table) {
        PyErr_Clear();
        Py_DECREF(dict);
        return;
    }
    e.table_ptr = table;
    e.list_ptr = lst;
    e.len = n;
    e.index_dict = dict;  // steals ref
    if (n > 0) {
        e.first_nd = PyList_GET_ITEM(lst, 0);
        e.mid_nd = PyList_GET_ITEM(lst, n / 2);
        e.last_nd = PyList_GET_ITEM(lst, n - 1);
        e.first_tid = get_dc_attr(e.first_nd, G.k_global_tensor_id);
        e.mid_tid = get_dc_attr(e.mid_nd, G.k_global_tensor_id);
        e.last_tid = get_dc_attr(e.last_nd, G.k_global_tensor_id);
        if (!e.first_tid || !e.mid_tid || !e.last_tid) {
            PyErr_Clear();
            e.clear();
        }
    }
}

static Py_ssize_t find_order_linear(PyObject* lst, PyObject* tensor_id) {
    Py_ssize_t n = PyList_GET_SIZE(lst);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* nd = PyList_GET_ITEM(lst, i);
        PyObject* tid = get_dc_attr(nd, G.k_global_tensor_id);
        if (!tid) return -2;
        int eq = (tid == tensor_id) ? 1 : PyObject_RichCompareBool(tid, tensor_id, Py_EQ);
        Py_DECREF(tid);
        if (eq < 0) return -2;
        if (eq == 1) return i;
    }
    return -1;
}

static PyObject* py_table_order_of(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "table_order_of(table, tensor_id)");
        return nullptr;
    }
    PyObject* table = args[0];
    PyObject* tensor_id = args[1];
    PyObject* lst = get_dc_attr(table, G.k_named_d_tensors);
    if (!lst) return nullptr;
    if (!PyList_Check(lst)) {
        Py_DECREF(lst);
        PyErr_SetString(PyExc_TypeError, "named_d_tensors must be a list");
        return nullptr;
    }
    Py_ssize_t n = PyList_GET_SIZE(lst);
    // Small tables: linear scan directly (always 100% fresh even under arbitrary mutation)
    if (n <= 64) {
        Py_ssize_t idx = find_order_linear(lst, tensor_id);
        Py_DECREF(lst);
        if (idx == -2) return nullptr;
        if (idx < 0) {
            raise_fail_not_found("tensor_id", tensor_id,
                "tensor " + repr_str(tensor_id) + " not in DTensorTable");
            return nullptr;
        }
        return PyLong_FromSsize_t(idx);
    }

    // Large tables: check weakref cache with element verification
    int hit_slot = -1;
    for (int s = 0; s < TABLE_CACHE_SLOTS; ++s) {
        TableCacheEntry& e = g_table_cache[s];
        if (e.weak_table != nullptr && e.table_ptr == table) {
            PyObject* alive = PyWeakref_GetObject(e.weak_table);
            if (alive == table && sample_matches(lst, n, e)) {
                hit_slot = s;
                break;
            }
            e.clear();
        }
    }

    if (hit_slot >= 0) {
        PyObject* val = PyDict_GetItemWithError(g_table_cache[hit_slot].index_dict, tensor_id);
        if (val != nullptr) {
            Py_ssize_t idx = PyLong_AsSsize_t(val);
            if (idx >= 0 && idx < n) {
                PyObject* nd = PyList_GET_ITEM(lst, idx);
                PyObject* actual_tid = get_dc_attr(nd, G.k_global_tensor_id);
                if (actual_tid) {
                    int eq = (actual_tid == tensor_id) ? 1 :
                        PyObject_RichCompareBool(actual_tid, tensor_id, Py_EQ);
                    Py_DECREF(actual_tid);
                    if (eq == 1) {
                        Py_INCREF(val);
                        Py_DECREF(lst);
                        return val;
                    }
                    if (eq < 0) {
                        Py_DECREF(lst);
                        return nullptr;
                    }
                }
            }
        } else if (PyErr_Occurred()) {
            Py_DECREF(lst);
            return nullptr;
        }
        // Cache missed or failed validation -> rebuild cache slot
        g_table_cache[hit_slot].clear();
    }

    PyObject* dict = build_index_dict_from_list(lst);
    if (!dict) {
        Py_DECREF(lst);
        return nullptr;
    }
    int slot = (hit_slot >= 0) ? hit_slot : g_table_cache_next;
    g_table_cache_next = (g_table_cache_next + 1) % TABLE_CACHE_SLOTS;
    Py_INCREF(dict);  // keep local ref for lookup below
    populate_table_cache(g_table_cache[slot], table, lst, dict);

    PyObject* res = PyDict_GetItemWithError(dict, tensor_id);
    if (res != nullptr) {
        Py_INCREF(res);
        Py_DECREF(dict);
        Py_DECREF(lst);
        return res;
    }
    Py_DECREF(dict);
    Py_DECREF(lst);
    if (PyErr_Occurred()) return nullptr;
    raise_fail_not_found("tensor_id", tensor_id,
        "tensor " + repr_str(tensor_id) + " not in DTensorTable");
    return nullptr;
}

// ---------------------------------------------------------------------------
// 3. Fast Intervals (int64 [K, 2] over Python buffer protocol)
// ---------------------------------------------------------------------------

struct Interval {
    int64_t lo;
    int64_t hi;
};

static bool read_intervals_from_obj(PyObject* obj, std::vector<Interval>& out) {
    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_RECORDS_RO) != 0) {
        return false;
    }
    if (view.ndim != 2 || view.shape[1] != 2 || view.itemsize != 8) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "intervals must be (K, 2) int64 array");
        return false;
    }
    // Verify int64 format ('q' or 'l' with size 8)
    if (view.format && view.format[0] != 'q' && view.format[0] != 'l') {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_TypeError, "intervals must have int64 dtype");
        return false;
    }
    Py_ssize_t n = view.shape[0];
    out.resize((size_t)n);
    const char* base = (const char*)view.buf;
    Py_ssize_t s0 = view.strides[0];
    Py_ssize_t s1 = view.strides[1];
    if (s1 == 8 && s0 == 16) {
        std::memcpy(out.data(), base, (size_t)n * sizeof(Interval));
    } else {
        for (Py_ssize_t i = 0; i < n; ++i) {
            out[(size_t)i].lo = *(const int64_t*)(base + i * s0);
            out[(size_t)i].hi = *(const int64_t*)(base + i * s0 + s1);
        }
    }
    PyBuffer_Release(&view);
    return true;
}

static bool read_1d_i64_from_obj(PyObject* obj, std::vector<int64_t>& out) {
    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_RECORDS_RO) != 0) {
        return false;
    }
    if (view.ndim != 1 || view.itemsize != 8) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "expected 1D int64 array");
        return false;
    }
    Py_ssize_t n = view.shape[0];
    out.resize((size_t)n);
    const char* base = (const char*)view.buf;
    Py_ssize_t s0 = view.strides[0];
    if (s0 == 8) {
        std::memcpy(out.data(), base, (size_t)n * sizeof(int64_t));
    } else {
        for (Py_ssize_t i = 0; i < n; ++i) {
            out[(size_t)i] = *(const int64_t*)(base + i * s0);
        }
    }
    PyBuffer_Release(&view);
    return true;
}

static PyObject* make_intervals_ndarray(const Interval* data, Py_ssize_t n) {
    if (n == 0 && G.empty_iv != nullptr) {
        Py_INCREF(G.empty_iv);
        return G.empty_iv;
    }
    PyObject* ba = PyByteArray_FromStringAndSize(nullptr, n * 16);
    if (!ba) return nullptr;
    if (n > 0) {
        std::memcpy(PyByteArray_AS_STRING(ba), data, (size_t)n * 16);
    }
    PyObject* shape_tup = PyTuple_New(2);
    PyObject* d0 = PyLong_FromSsize_t(n);
    PyObject* d1 = PyLong_FromLong(2);
    if (!shape_tup || !d0 || !d1) {
        Py_DECREF(ba);
        Py_XDECREF(shape_tup);
        Py_XDECREF(d0);
        Py_XDECREF(d1);
        return nullptr;
    }
    PyTuple_SET_ITEM(shape_tup, 0, d0);
    PyTuple_SET_ITEM(shape_tup, 1, d1);

    PyObject* kw = PyDict_New();
    if (!kw) {
        Py_DECREF(ba);
        Py_DECREF(shape_tup);
        return nullptr;
    }
    PyDict_SetItemString(kw, "dtype", G.np_int64);
    PyDict_SetItemString(kw, "buffer", ba);
    PyObject* args_tup = PyTuple_New(1);
    if (!args_tup) {
        Py_DECREF(ba);
        Py_DECREF(shape_tup);
        Py_DECREF(kw);
        return nullptr;
    }
    PyTuple_SET_ITEM(args_tup, 0, shape_tup);  // steals shape_tup
    PyObject* arr = PyObject_Call(G.np_ndarray, args_tup, kw);
    Py_DECREF(args_tup);
    Py_DECREF(kw);
    Py_DECREF(ba);
    return arr;
}

static PyObject* make_1d_i64_ndarray(const int64_t* data, Py_ssize_t n) {
    PyObject* ba = PyByteArray_FromStringAndSize(nullptr, n * 8);
    if (!ba) return nullptr;
    if (n > 0) {
        std::memcpy(PyByteArray_AS_STRING(ba), data, (size_t)n * 8);
    }
    PyObject* shape_tup = PyTuple_New(1);
    PyObject* d0 = PyLong_FromSsize_t(n);
    if (!shape_tup || !d0) {
        Py_DECREF(ba);
        Py_XDECREF(shape_tup);
        Py_XDECREF(d0);
        return nullptr;
    }
    PyTuple_SET_ITEM(shape_tup, 0, d0);
    PyObject* kw = PyDict_New();
    PyObject* args_tup = PyTuple_New(1);
    if (!kw || !args_tup) {
        Py_DECREF(ba);
        Py_DECREF(shape_tup);
        Py_XDECREF(kw);
        Py_XDECREF(args_tup);
        return nullptr;
    }
    PyDict_SetItemString(kw, "dtype", G.np_int64);
    PyDict_SetItemString(kw, "buffer", ba);
    PyTuple_SET_ITEM(args_tup, 0, shape_tup);
    PyObject* arr = PyObject_Call(G.np_ndarray, args_tup, kw);
    Py_DECREF(args_tup);
    Py_DECREF(kw);
    Py_DECREF(ba);
    return arr;
}

static std::vector<Interval> cpp_iv_normalize(std::vector<Interval> iv) {
    iv.erase(std::remove_if(iv.begin(), iv.end(),
                            [](const Interval& x) { return x.hi <= x.lo; }),
             iv.end());
    if (iv.empty()) return {};
    std::stable_sort(iv.begin(), iv.end(),
                     [](const Interval& a, const Interval& b) { return a.lo < b.lo; });
    std::vector<Interval> out;
    out.reserve(iv.size());
    out.push_back(iv[0]);
    for (size_t i = 1; i < iv.size(); ++i) {
        if (iv[i].lo <= out.back().hi) {
            if (iv[i].hi > out.back().hi) out.back().hi = iv[i].hi;
        } else {
            out.push_back(iv[i]);
        }
    }
    return out;
}

static std::vector<Interval> cpp_iv_intersect(const std::vector<Interval>& a,
                                              const std::vector<Interval>& b) {
    std::vector<Interval> out;
    if (a.empty() || b.empty()) return out;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        int64_t s = a[i].lo > b[j].lo ? a[i].lo : b[j].lo;
        int64_t e = a[i].hi < b[j].hi ? a[i].hi : b[j].hi;
        if (s < e) out.push_back({s, e});
        if (a[i].hi < b[j].hi) {
            ++i;
        } else {
            ++j;
        }
    }
    return out;
}

static std::vector<Interval> cpp_iv_subtract(const std::vector<Interval>& a,
                                             const std::vector<Interval>& b) {
    if (a.empty() || b.empty()) return a;
    std::vector<Interval> out;
    size_t j = 0;
    for (const auto& cur_iv : a) {
        int64_t cur = cur_iv.lo;
        int64_t end = cur_iv.hi;
        while (j < b.size() && b[j].hi <= cur) ++j;
        size_t k = j;
        while (k < b.size() && b[k].lo < end) {
            if (b[k].lo > cur) out.push_back({cur, b[k].lo});
            if (b[k].hi > cur) cur = b[k].hi;
            if (cur >= end) break;
            ++k;
        }
        if (cur < end) out.push_back({cur, end});
    }
    return out;
}

static void cpp_box_to_intervals(const std::vector<int64_t>& shape,
                                 const std::vector<int64_t>& lo,
                                 const std::vector<int64_t>& hi,
                                 std::vector<Interval>& out) {
    out.clear();
    size_t nd = shape.size();
    if (nd == 0) {
        out.push_back({0, 1});
        return;
    }
    for (size_t d = 0; d < nd; ++d) {
        if (hi[d] <= lo[d]) return;
    }
    std::vector<int64_t> strides(nd, 1);
    for (Py_ssize_t d = (Py_ssize_t)nd - 2; d >= 0; --d) {
        strides[(size_t)d] = strides[(size_t)d + 1] * shape[(size_t)d + 1];
    }
    size_t k = nd - 1;
    while (k > 0 && lo[k] == 0 && hi[k] == shape[k]) --k;
    int64_t run = (hi[k] - lo[k]) * strides[k];
    int64_t base = lo[k] * strides[k];
    if (k == 0) {
        out.push_back({base, base + run});
        return;
    }
    size_t total = 1;
    for (size_t d = 0; d < k; ++d) {
        total *= (size_t)(hi[d] - lo[d]);
    }
    out.reserve(total);
    std::vector<int64_t> coord(k);
    for (size_t d = 0; d < k; ++d) coord[d] = lo[d];
    while (true) {
        int64_t s = base;
        for (size_t d = 0; d < k; ++d) s += coord[d] * strides[d];
        out.push_back({s, s + run});
        Py_ssize_t d = (Py_ssize_t)k - 1;
        while (d >= 0) {
            ++coord[(size_t)d];
            if (coord[(size_t)d] < hi[(size_t)d]) break;
            coord[(size_t)d] = lo[(size_t)d];
            --d;
        }
        if (d < 0) break;
    }
}

static PyObject* py_iv_total(PyObject* /*self*/, PyObject* iv_obj) {
    std::vector<Interval> iv;
    if (!read_intervals_from_obj(iv_obj, iv)) return nullptr;
    int64_t total = 0;
    for (const auto& x : iv) total += (x.hi - x.lo);
    return PyLong_FromLongLong(total);
}

static PyObject* py_iv_normalize(PyObject* /*self*/, PyObject* iv_obj) {
    std::vector<Interval> iv;
    if (!read_intervals_from_obj(iv_obj, iv)) return nullptr;
    auto out = cpp_iv_normalize(std::move(iv));
    return make_intervals_ndarray(out.data(), (Py_ssize_t)out.size());
}

static PyObject* py_iv_intersect(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "iv_intersect(a, b)");
        return nullptr;
    }
    std::vector<Interval> a, b;
    if (!read_intervals_from_obj(args[0], a)) return nullptr;
    if (!read_intervals_from_obj(args[1], b)) return nullptr;
    auto out = cpp_iv_intersect(a, b);
    return make_intervals_ndarray(out.data(), (Py_ssize_t)out.size());
}

static PyObject* py_iv_subtract(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "iv_subtract(a, b)");
        return nullptr;
    }
    std::vector<Interval> a, b;
    if (!read_intervals_from_obj(args[0], a)) return nullptr;
    if (!read_intervals_from_obj(args[1], b)) return nullptr;
    if (a.empty() || b.empty()) {
        Py_INCREF(args[0]);
        return args[0];
    }
    auto out = cpp_iv_subtract(a, b);
    return make_intervals_ndarray(out.data(), (Py_ssize_t)out.size());
}

static PyObject* py_iv_prefix(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "iv_prefix(iv, points)");
        return nullptr;
    }
    std::vector<Interval> iv;
    std::vector<int64_t> pts;
    if (!read_intervals_from_obj(args[0], iv)) return nullptr;
    if (!read_1d_i64_from_obj(args[1], pts)) return nullptr;
    if (iv.empty()) {
        if (!pts.empty()) {
            raise_fail_arg("range", "point outside owned intervals");
            return nullptr;
        }
        return make_1d_i64_ndarray(nullptr, 0);
    }
    std::vector<int64_t> cum(iv.size() + 1, 0);
    for (size_t i = 0; i < iv.size(); ++i) {
        cum[i + 1] = cum[i] + (iv[i].hi - iv[i].lo);
    }
    std::vector<int64_t> res(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        int64_t pt = pts[i];
        auto it = std::upper_bound(iv.begin(), iv.end(), pt,
                                   [](int64_t val, const Interval& elem) { return val < elem.lo; });
        if (it == iv.begin()) {
            raise_fail_arg("range", "point outside owned intervals");
            return nullptr;
        }
        size_t k = (size_t)(it - iv.begin() - 1);
        if (pt >= iv[k].hi) {
            raise_fail_arg("range", "point outside owned intervals");
            return nullptr;
        }
        res[i] = cum[k] + (pt - iv[k].lo);
    }
    return make_1d_i64_ndarray(res.data(), (Py_ssize_t)res.size());
}

static bool extract_int_seq(PyObject* seq_obj, const char* arg_name,
                            std::vector<int64_t>& out, bool check_non_negative, bool conn = false) {
    PyObject* fast = PySequence_Fast(seq_obj, "expected sequence of ints");
    if (!fast) return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    out.resize((size_t)n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
        int64_t v = 0;
        if (!as_int64_coerce(item, v)) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_TypeError, "expected int element");
            return false;
        }
        out[(size_t)i] = v;
    }
    Py_DECREF(fast);
    if (check_non_negative) {
        for (int64_t v : out) {
            if (v < 0) {
                std::string msg = "negative dimension in shape (";
                for (size_t i = 0; i < out.size(); ++i) {
                    if (i) msg += ", ";
                    msg += std::to_string(out[i]);
                }
                if (out.size() == 1) msg += ",";
                msg += ")";
                raise_fail_arg_ex(arg_name, msg, conn);
                return false;
            }
        }
    }
    return true;
}

static PyObject* py_box_to_intervals(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "box_to_intervals(shape, lo, hi)");
        return nullptr;
    }
    std::vector<int64_t> shape, lo, hi;
    if (!extract_int_seq(args[0], "global_shape", shape, true)) return nullptr;
    if (!extract_int_seq(args[1], "lo", lo, false)) return nullptr;
    if (!extract_int_seq(args[2], "hi", hi, false)) return nullptr;
    std::vector<Interval> out;
    cpp_box_to_intervals(shape, lo, hi, out);
    return make_intervals_ndarray(out.data(), (Py_ssize_t)out.size());
}

// ---------------------------------------------------------------------------
// 4. Mesh Resolution (StorageMesh & ComputeMesh)
// ---------------------------------------------------------------------------

struct SliceRange {
    int64_t start;
    int64_t stop;
    int64_t step;
    int64_t len;
};

struct SliceLayer {
    std::vector<int64_t> inner_shape;
    std::vector<SliceRange> ranges;
};

struct LiteralCols {
    bool is_literal = false;
    std::vector<std::pair<int64_t, int64_t>> cols;  // sorted (col_mod, rank)
    std::vector<uint8_t> dense_present;
    std::vector<int64_t> dense_rank;

    bool lookup(int64_t col, int64_t& rank_out) const {
        if (!is_literal) {
            rank_out = col;
            return true;
        }
        if (!dense_present.empty()) {
            if (col < 0 || (size_t)col >= dense_present.size() || !dense_present[(size_t)col]) {
                return false;
            }
            rank_out = dense_rank[(size_t)col];
            return true;
        }
        auto it = std::lower_bound(cols.begin(), cols.end(), col,
                                   [](const auto& p, int64_t k) { return p.first < k; });
        if (it != cols.end() && it->first == col) {
            rank_out = it->second;
            return true;
        }
        return false;
    }
};

static inline bool tag_int_cpp(PyObject* tagged, PyObject* tag1, PyObject* tag2, int64_t& out) {
    PyObject* tp = (PyObject*)Py_TYPE(tagged);
    if (tp != tag1 && (tag2 == nullptr || tp != tag2)) {
        std::string expected = ((PyTypeObject*)tag1)->tp_name;
        if (tag2) expected += std::string("/") + ((PyTypeObject*)tag2)->tp_name;
        raise_fail_arg("mesh", "expected tag " + expected + ", got " + repr_str(tagged));
        return false;
    }
    PyObject* val = PyObject_GetAttr(tagged, G.k_value);
    if (!val) return false;
    int64_t v = 0;
    bool ok = as_int64(val, v);
    Py_DECREF(val);
    if (!ok) {
        PyErr_SetString(PyExc_ValueError, "tagged int overflow or invalid");
        return false;
    }
    out = v;
    return true;
}

static bool adjust_slice_cpp(PyObject* slice_obj, int64_t size, SliceRange& out) {
    if (slice_obj == Py_None) {
        out = {0, size, 1, size};
        return true;
    }
    PyObject* s_start = get_dc_attr(slice_obj, G.k_start);
    PyObject* s_stop = get_dc_attr(slice_obj, G.k_stop);
    PyObject* s_step = get_dc_attr(slice_obj, G.k_step);
    if (!s_start || !s_stop || !s_step) {
        Py_XDECREF(s_start);
        Py_XDECREF(s_stop);
        Py_XDECREF(s_step);
        return false;
    }
    PyObject* py_slice = PySlice_New(s_start, s_stop, s_step);
    Py_DECREF(s_start);
    Py_DECREF(s_stop);
    Py_DECREF(s_step);
    if (!py_slice) return false;

    Py_ssize_t start = 0, stop = 0, step = 0, slicelength = 0;
    int rc = PySlice_Unpack(py_slice, &start, &stop, &step);
    Py_DECREF(py_slice);
    if (rc < 0) return false;
    slicelength = PySlice_AdjustIndices((Py_ssize_t)size, &start, &stop, step);
    out = {(int64_t)start, (int64_t)stop, (int64_t)step, (int64_t)slicelength};
    return true;
}

struct StorageMeshPlan {
    std::vector<int64_t> shape;
    int64_t width = 0;
    int64_t rows = 0;
    LiteralCols literal;
    std::vector<SliceLayer> slices;  // innermost-to-outermost like mesh.py
    bool needs_py_fallback = false;
};

static bool safe_mul_i64(int64_t a, int64_t b, int64_t& out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<int64_t>::max() / b) return false;
    out = a * b;
    return true;
}

static bool build_storage_mesh_plan(PyObject* mesh, StorageMeshPlan& plan) {
    // Walk outer -> inner collecting transforms iteratively
    struct LayerRef {
        bool is_reshape;
        PyObject* node;
    };
    std::vector<LayerRef> chain;
    PyObject* cur = mesh;
    while (!is_exact(cur, G.SlotOuterProductMesh)) {
        if (is_exact(cur, G.ReshapedMesh)) {
            chain.push_back({true, cur});
        } else if (is_exact(cur, G.SlicedMesh)) {
            chain.push_back({false, cur});
        } else {
            raise_fail_arg("mesh", std::string(Py_TYPE(cur)->tp_name) + " is not a StorageMesh branch");
            return false;
        }
        PyObject* next = get_dc_attr(cur, G.k_underlying_mesh);
        if (!next) return false;
        // Borrow via cur won't vanish during single call since root keeps tree alive
        Py_DECREF(next);
        cur = next;
    }

    // Validate base SlotOuterProductMesh
    PyObject* t_slots = get_dc_attr(cur, G.k_tensor_slots);
    PyObject* c_slots = get_dc_attr(cur, G.k_content_slots);
    if (!t_slots || !c_slots) {
        Py_XDECREF(t_slots);
        Py_XDECREF(c_slots);
        return false;
    }
    if (!is_exact(t_slots, G.ArrangedMesh)) {
        Py_DECREF(t_slots);
        Py_DECREF(c_slots);
        raise_fail_arg("mesh", "tensor_slots must be an ArrangedMesh");
        return false;
    }
    PyObject* t_size_obj = get_dc_attr(t_slots, G.k_size);
    if (!t_size_obj) {
        Py_DECREF(t_slots);
        Py_DECREF(c_slots);
        return false;
    }
    int64_t rows = 0;
    bool ok_t = tag_int_cpp(t_size_obj, G.ConstantOne, G.TensorCount, rows);
    Py_DECREF(t_size_obj);
    Py_DECREF(t_slots);
    if (!ok_t) {
        Py_DECREF(c_slots);
        return false;
    }

    int64_t width = 0;
    if (is_exact(c_slots, G.ArrangedMesh)) {
        PyObject* c_size_obj = get_dc_attr(c_slots, G.k_size);
        if (!c_size_obj) {
            Py_DECREF(c_slots);
            return false;
        }
        bool ok_w = tag_int_cpp(c_size_obj, G.WorldSize, nullptr, width);
        Py_DECREF(c_size_obj);
        if (!ok_w) {
            Py_DECREF(c_slots);
            return false;
        }
        plan.literal.is_literal = false;
    } else if (is_exact(c_slots, G.LiteralMesh)) {
        PyObject* c_max_obj = get_dc_attr(c_slots, G.k_max);
        if (!c_max_obj) {
            Py_DECREF(c_slots);
            return false;
        }
        bool ok_w = tag_int_cpp(c_max_obj, G.WorldSize, nullptr, width);
        Py_DECREF(c_max_obj);
        if (!ok_w) {
            Py_DECREF(c_slots);
            return false;
        }
        if (rows > 0) {
            plan.literal.is_literal = true;
            PyObject* ranks_obj = get_dc_attr(c_slots, G.k_ranks);
            if (!ranks_obj) {
                Py_DECREF(c_slots);
                return false;
            }
            PyObject* fast = PySequence_Fast(ranks_obj, "ranks must be sequence");
            Py_DECREF(ranks_obj);
            if (!fast) {
                Py_DECREF(c_slots);
                return false;
            }
            Py_ssize_t rn = PySequence_Fast_GET_SIZE(fast);
            std::unordered_map<int64_t, int64_t> col_map;
            col_map.reserve((size_t)rn);
            for (Py_ssize_t i = 0; i < rn; ++i) {
                int64_t rv = 0;
                if (!as_int64(PySequence_Fast_GET_ITEM(fast, i), rv)) {
                    Py_DECREF(fast);
                    Py_DECREF(c_slots);
                    PyErr_SetString(PyExc_TypeError, "LiteralMesh rank must be int");
                    return false;
                }
                if (rv < -width || rv >= width) {
                    Py_DECREF(fast);
                    Py_DECREF(c_slots);
                    PyErr_Format(PyExc_IndexError,
                                 "index %lld is out of bounds for axis 1 with size %lld",
                                 (long long)rv, (long long)width);
                    return false;
                }
                int64_t col = ((rv % width) + width) % width;
                col_map[col] = rv;
            }
            Py_DECREF(fast);
            if (width <= 8192 && !col_map.empty()) {
                plan.literal.dense_present.assign((size_t)width, 0);
                plan.literal.dense_rank.assign((size_t)width, 0);
                for (const auto& kv : col_map) {
                    plan.literal.dense_present[(size_t)kv.first] = 1;
                    plan.literal.dense_rank[(size_t)kv.first] = kv.second;
                }
            } else {
                plan.literal.cols.assign(col_map.begin(), col_map.end());
                std::sort(plan.literal.cols.begin(), plan.literal.cols.end());
            }
        }
    } else {
        std::string msg = std::string(Py_TYPE(c_slots)->tp_name) + " is not a ContentSlotsMesh branch";
        Py_DECREF(c_slots);
        raise_fail_arg("mesh", msg);
        return false;
    }
    Py_DECREF(c_slots);

    if (rows < 0 || width < 0) {
        PyErr_SetString(PyExc_ValueError, "negative dimensions are not allowed");
        return false;
    }
    int64_t base_total = 0;
    if (!safe_mul_i64(rows, width, base_total)) {
        PyErr_SetString(PyExc_ValueError, "storage mesh dimensions exceed the int64 slot index range");
        return false;
    }

    plan.rows = rows;
    plan.width = width;
    plan.shape = {rows, width};

    // Apply layers innermost -> outermost
    for (Py_ssize_t li = (Py_ssize_t)chain.size() - 1; li >= 0; --li) {
        const auto& layer = chain[(size_t)li];
        if (layer.is_reshape) {
            PyObject* shape_obj = get_dc_attr(layer.node, G.k_shape);
            if (!shape_obj) return false;
            PyObject* fast = PySequence_Fast(shape_obj, "shape must be sequence");
            Py_DECREF(shape_obj);
            if (!fast) return false;
            Py_ssize_t nd = PySequence_Fast_GET_SIZE(fast);
            std::vector<int64_t> new_shape((size_t)nd);
            int64_t new_prod = 1;
            int64_t cur_prod = 1;
            for (int64_t d : plan.shape) cur_prod *= d;
            for (Py_ssize_t i = 0; i < nd; ++i) {
                PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
                int64_t dv = 0;
                if (!as_int64_strict(item, dv) || dv < 0 || nd > 32) {
                    Py_DECREF(fast);
                    plan.needs_py_fallback = true;
                    return true;
                }
                if (!safe_mul_i64(new_prod, dv, new_prod)) {
                    Py_DECREF(fast);
                    plan.needs_py_fallback = true;
                    return true;
                }
                new_shape[(size_t)i] = dv;
            }
            Py_DECREF(fast);
            if (new_prod != cur_prod) {
                raise_fail_arg("mesh", "reshape changes mesh size");
                return false;
            }
            plan.shape = std::move(new_shape);
        } else {
            PyObject* slices_obj = get_dc_attr(layer.node, G.k_slices);
            if (!slices_obj) return false;
            PyObject* fast = PySequence_Fast(slices_obj, "slices must be sequence");
            Py_DECREF(slices_obj);
            if (!fast) return false;
            Py_ssize_t sn = PySequence_Fast_GET_SIZE(fast);
            if ((size_t)sn != plan.shape.size()) {
                Py_DECREF(fast);
                raise_fail_arg("mesh", "slices != mesh ndim");
                return false;
            }
            SliceLayer sl;
            sl.inner_shape = plan.shape;
            sl.ranges.resize((size_t)sn);
            std::vector<int64_t> out_shape((size_t)sn);
            bool nontrivial = false;
            for (Py_ssize_t d = 0; d < sn; ++d) {
                if (!adjust_slice_cpp(PySequence_Fast_GET_ITEM(fast, d),
                                      plan.shape[(size_t)d], sl.ranges[(size_t)d])) {
                    Py_DECREF(fast);
                    return false;
                }
                if (sl.ranges[(size_t)d].len == 0) {
                    Py_DECREF(fast);
                    raise_fail_arg("mesh", "sliced mesh is empty");
                    return false;
                }
                out_shape[(size_t)d] = sl.ranges[(size_t)d].len;
                if (sl.ranges[(size_t)d].start != 0 ||
                    sl.ranges[(size_t)d].step != 1 ||
                    sl.ranges[(size_t)d].len != plan.shape[(size_t)d]) {
                    nontrivial = true;
                }
            }
            Py_DECREF(fast);
            if (nontrivial) {
                plan.slices.push_back(std::move(sl));
            }
            plan.shape = std::move(out_shape);
        }
    }
    return true;
}

// Evaluate StorageMesh into packed (t, w) cell uint64_t pairs: (t << 32) | w
// Actually t can be up to INT_MAX and w up to INT_MAX; use struct CellTW {int64_t t, w;}
struct CellTW {
    int64_t t;
    int64_t w;
    bool operator==(const CellTW& o) const { return t == o.t && w == o.w; }
    bool operator<(const CellTW& o) const { return t < o.t || (t == o.t && w < o.w); }
};

static bool eval_storage_mesh_cells(PyObject* mesh, std::vector<CellTW>& out, bool& used_fallback) {
    out.clear();
    used_fallback = false;
    StorageMeshPlan plan;
    if (!build_storage_mesh_plan(mesh, plan)) return false;
    if (plan.needs_py_fallback) {
        used_fallback = true;
        return true;
    }

    int64_t size = 1;
    for (int64_t d : plan.shape) size *= d;
    if (size == 0 || plan.width == 0) return true;

    // Fast path 1: Full grid, no slices, Literal columns
    if (plan.slices.empty()) {
        if (!plan.literal.is_literal) {
            out.reserve((size_t)size);
            for (int64_t t = 0; t < plan.rows; ++t) {
                for (int64_t w = 0; w < plan.width; ++w) {
                    out.push_back({t, w});
                }
            }
            return true;
        }
        int64_t rcnt = size / plan.width;
        if (!plan.literal.dense_present.empty()) {
            for (int64_t t = 0; t < rcnt; ++t) {
                for (int64_t c = 0; c < plan.width; ++c) {
                    if (plan.literal.dense_present[(size_t)c]) {
                        int64_t slot = t * plan.width + plan.literal.dense_rank[(size_t)c];
                        if (slot >= 0) out.push_back({slot / plan.width, slot % plan.width});
                    }
                }
            }
        } else {
            out.reserve((size_t)(rcnt * (int64_t)plan.literal.cols.size()));
            for (int64_t t = 0; t < rcnt; ++t) {
                for (const auto& kv : plan.literal.cols) {
                    int64_t slot = t * plan.width + kv.second;
                    if (slot >= 0) out.push_back({slot / plan.width, slot % plan.width});
                }
            }
        }
        return true;
    }

    // Fast path 2: Single rectangular 2D slice (no reshape, shape ndim == 2, slices.size() == 1)
    if (plan.slices.size() == 1 && plan.shape.size() == 2 &&
        plan.slices[0].inner_shape.size() == 2 &&
        plan.slices[0].inner_shape[0] == plan.rows &&
        plan.slices[0].inner_shape[1] == plan.width) {
        const auto& r0 = plan.slices[0].ranges[0];
        const auto& r1 = plan.slices[0].ranges[1];
        out.reserve((size_t)(r0.len * r1.len));
        if (!plan.literal.is_literal) {
            for (int64_t i = 0; i < r0.len; ++i) {
                int64_t t = r0.start + i * r0.step;
                for (int64_t j = 0; j < r1.len; ++j) {
                    out.push_back({t, r1.start + j * r1.step});
                }
            }
        } else {
            for (int64_t i = 0; i < r0.len; ++i) {
                int64_t t = r0.start + i * r0.step;
                for (int64_t j = 0; j < r1.len; ++j) {
                    int64_t c = r1.start + j * r1.step;
                    int64_t rank = 0;
                    if (plan.literal.lookup(c, rank)) {
                        int64_t slot = t * plan.width + rank;
                        if (slot >= 0) out.push_back({slot / plan.width, slot % plan.width});
                    }
                }
            }
        }
        return true;
    }

    // General unslice loop backwards in C++ int64_t
    out.reserve((size_t)size);
    for (int64_t idx = 0; idx < size; ++idx) {
        int64_t cur = idx;
        for (Py_ssize_t si = (Py_ssize_t)plan.slices.size() - 1; si >= 0; --si) {
            const auto& sl = plan.slices[(size_t)si];
            int64_t mapped = 0;
            int64_t stride = 1;
            int64_t f = cur;
            for (Py_ssize_t d = (Py_ssize_t)sl.inner_shape.size() - 1; d >= 0; --d) {
                const auto& rg = sl.ranges[(size_t)d];
                int64_t coord;
                if (rg.len == 1) {
                    coord = rg.start;
                } else {
                    int64_t rem = f % rg.len;
                    f /= rg.len;
                    coord = rg.start + rem * rg.step;
                }
                mapped += coord * stride;
                stride *= sl.inner_shape[(size_t)d];
            }
            cur = mapped;
        }
        int64_t row = cur / plan.width;
        int64_t col = cur % plan.width;
        if (!plan.literal.is_literal) {
            out.push_back({row, col});
        } else {
            int64_t rank = 0;
            if (plan.literal.lookup(col, rank)) {
                int64_t slot = row * plan.width + rank;
                if (slot >= 0) out.push_back({slot / plan.width, slot % plan.width});
            }
        }
    }
    return true;
}

static PyObject* py_storage_mesh_cells(PyObject* /*self*/, PyObject* mesh) {
    std::vector<CellTW> cells;
    bool used_fallback = false;
    if (!eval_storage_mesh_cells(mesh, cells, used_fallback)) return nullptr;
    if (used_fallback) Py_RETURN_NONE;
    PyObject* out = PySet_New(nullptr);
    if (!out) return nullptr;
    for (const auto& c : cells) {
        PyObject* t_obj = PyLong_FromLongLong(c.t);
        PyObject* w_obj = PyLong_FromLongLong(c.w);
        if (!t_obj || !w_obj) {
            Py_XDECREF(t_obj);
            Py_XDECREF(w_obj);
            Py_DECREF(out);
            return nullptr;
        }
        PyObject* tup = PyTuple_New(2);
        if (!tup) {
            Py_DECREF(t_obj);
            Py_DECREF(w_obj);
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, 0, t_obj);
        PyTuple_SET_ITEM(tup, 1, w_obj);
        int rc = PySet_Add(out, tup);
        Py_DECREF(tup);
        if (rc < 0) {
            Py_DECREF(out);
            return nullptr;
        }
    }
    return out;
}

// Evaluate ComputeMesh or StorageMesh into flat participant array & mesh_shape
// For side == "storage", validates single-tensor row == 0.
struct ResolvedParticipantMesh {
    std::vector<int64_t> shape;
    std::vector<int64_t> cells;  // flat row-major participant rank or -1
    bool needs_py_fallback = false;
};

static bool eval_compute_mesh(PyObject* mesh, ResolvedParticipantMesh& out) {
    // Unwrap transforms recursively
    if (is_exact(mesh, G.LiteralMesh)) {
        PyObject* max_obj = get_dc_attr(mesh, G.k_max);
        if (!max_obj) return false;
        int64_t dummy_w = 0;
        bool ok = tag_int_cpp(max_obj, G.WorldSize, nullptr, dummy_w);
        Py_DECREF(max_obj);
        if (!ok) return false;
        PyObject* ranks_obj = get_dc_attr(mesh, G.k_ranks);
        if (!ranks_obj) return false;
        std::vector<int64_t> ranks;
        bool ok2 = extract_int_seq(ranks_obj, "ranks", ranks, false);
        Py_DECREF(ranks_obj);
        if (!ok2) return false;
        out.shape = {(int64_t)ranks.size()};
        out.cells = std::move(ranks);
        return true;
    }
    if (is_exact(mesh, G.ArrangedMesh)) {
        PyObject* sz_obj = get_dc_attr(mesh, G.k_size);
        if (!sz_obj) return false;
        int64_t sz = 0;
        bool ok = tag_int_cpp(sz_obj, G.WorldSize, nullptr, sz);
        Py_DECREF(sz_obj);
        if (!ok) return false;
        out.shape = {sz};
        out.cells.resize((size_t)sz);
        for (int64_t i = 0; i < sz; ++i) out.cells[(size_t)i] = i;
        return true;
    }
    if (!is_exact(mesh, G.ReshapedMesh) && !is_exact(mesh, G.PermutedMesh) &&
        !is_exact(mesh, G.SlicedMesh)) {
        raise_fail_arg("mesh", std::string(Py_TYPE(mesh)->tp_name) + " is not a ComputeMesh branch");
        return false;
    }
    PyObject* under = get_dc_attr(mesh, G.k_underlying_mesh);
    if (!under) return false;
    bool ok = eval_compute_mesh(under, out);
    Py_DECREF(under);
    if (!ok || out.needs_py_fallback) return ok;

    if (is_exact(mesh, G.ReshapedMesh)) {
        PyObject* sh_obj = get_dc_attr(mesh, G.k_shape);
        if (!sh_obj) return false;
        std::vector<int64_t> new_shape;
        PyObject* fast = PySequence_Fast(sh_obj, "shape must be sequence");
        Py_DECREF(sh_obj);
        if (!fast) return false;
        Py_ssize_t nd = PySequence_Fast_GET_SIZE(fast);
        int64_t new_prod = 1;
        for (Py_ssize_t i = 0; i < nd; ++i) {
            int64_t dv = 0;
            if (!as_int64_strict(PySequence_Fast_GET_ITEM(fast, i), dv) || dv < 0) {
                Py_DECREF(fast);
                out.needs_py_fallback = true;
                return true;
            }
            if (!safe_mul_i64(new_prod, dv, new_prod)) {
                Py_DECREF(fast);
                out.needs_py_fallback = true;
                return true;
            }
            new_shape.push_back(dv);
        }
        Py_DECREF(fast);
        int64_t cur_prod = 1;
        for (int64_t d : out.shape) cur_prod *= d;
        if (new_prod != cur_prod) {
            raise_fail_arg("mesh", "reshape changes mesh size");
            return false;
        }
        out.shape = std::move(new_shape);
        return true;
    }
    if (is_exact(mesh, G.PermutedMesh)) {
        PyObject* perm_obj = get_dc_attr(mesh, G.k_permutation);
        if (!perm_obj) return false;
        std::vector<int64_t> perm;
        bool ok_p = extract_int_seq(perm_obj, "permutation", perm, false);
        Py_DECREF(perm_obj);
        if (!ok_p) return false;
        size_t nd = out.shape.size();
        if (perm.size() != nd) {
            raise_fail_arg("mesh", "bad permutation for mesh ndim");
            return false;
        }
        std::vector<bool> seen(nd, false);
        for (int64_t p : perm) {
            if (p < 0 || (size_t)p >= nd || seen[(size_t)p]) {
                raise_fail_arg("mesh", "bad permutation for mesh ndim");
                return false;
            }
            seen[(size_t)p] = true;
        }
        std::vector<int64_t> in_strides(nd, 1);
        for (Py_ssize_t d = (Py_ssize_t)nd - 2; d >= 0; --d) {
            in_strides[(size_t)d] = in_strides[(size_t)d + 1] * out.shape[(size_t)d + 1];
        }
        std::vector<int64_t> new_shape(nd);
        std::vector<int64_t> perm_strides(nd);
        for (size_t d = 0; d < nd; ++d) {
            new_shape[d] = out.shape[(size_t)perm[d]];
            perm_strides[d] = in_strides[(size_t)perm[d]];
        }
        std::vector<int64_t> new_cells(out.cells.size());
        std::vector<int64_t> coord(nd, 0);
        for (size_t idx = 0; idx < new_cells.size(); ++idx) {
            int64_t src_off = 0;
            for (size_t d = 0; d < nd; ++d) src_off += coord[d] * perm_strides[d];
            new_cells[idx] = out.cells[(size_t)src_off];
            for (Py_ssize_t d = (Py_ssize_t)nd - 1; d >= 0; --d) {
                if (++coord[(size_t)d] < new_shape[(size_t)d]) break;
                coord[(size_t)d] = 0;
            }
        }
        out.shape = std::move(new_shape);
        out.cells = std::move(new_cells);
        return true;
    }
    // SlicedMesh
    PyObject* sl_obj = get_dc_attr(mesh, G.k_slices);
    if (!sl_obj) return false;
    PyObject* fast = PySequence_Fast(sl_obj, "slices must be sequence");
    Py_DECREF(sl_obj);
    if (!fast) return false;
    Py_ssize_t sn = PySequence_Fast_GET_SIZE(fast);
    if ((size_t)sn != out.shape.size()) {
        Py_DECREF(fast);
        raise_fail_arg("mesh", "slices != mesh ndim");
        return false;
    }
    std::vector<SliceRange> ranges((size_t)sn);
    std::vector<int64_t> new_shape((size_t)sn);
    int64_t total = 1;
    for (Py_ssize_t d = 0; d < sn; ++d) {
        if (!adjust_slice_cpp(PySequence_Fast_GET_ITEM(fast, d), out.shape[(size_t)d], ranges[(size_t)d])) {
            Py_DECREF(fast);
            return false;
        }
        if (ranges[(size_t)d].len == 0) {
            Py_DECREF(fast);
            raise_fail_arg("mesh", "sliced mesh is empty");
            return false;
        }
        new_shape[(size_t)d] = ranges[(size_t)d].len;
        total *= new_shape[(size_t)d];
    }
    Py_DECREF(fast);

    std::vector<int64_t> in_strides((size_t)sn, 1);
    for (Py_ssize_t d = sn - 2; d >= 0; --d) {
        in_strides[(size_t)d] = in_strides[(size_t)d + 1] * out.shape[(size_t)d + 1];
    }
    std::vector<int64_t> new_cells((size_t)total);
    std::vector<int64_t> coord((size_t)sn, 0);
    for (int64_t idx = 0; idx < total; ++idx) {
        int64_t src_off = 0;
        for (size_t d = 0; d < (size_t)sn; ++d) {
            src_off += (ranges[d].start + coord[d] * ranges[d].step) * in_strides[d];
        }
        new_cells[(size_t)idx] = out.cells[(size_t)src_off];
        for (Py_ssize_t d = sn - 1; d >= 0; --d) {
            if (++coord[(size_t)d] < new_shape[(size_t)d]) break;
            coord[(size_t)d] = 0;
        }
    }
    out.shape = std::move(new_shape);
    out.cells = std::move(new_cells);
    return true;
}

static bool eval_storage_participant_mesh(PyObject* mesh, const std::string& tid_str,
                                          ResolvedParticipantMesh& out) {
    StorageMeshPlan plan;
    if (!build_storage_mesh_plan(mesh, plan)) return false;
    if (plan.needs_py_fallback) {
        out.needs_py_fallback = true;
        return true;
    }
    out.shape = plan.shape;
    int64_t size = 1;
    for (int64_t d : plan.shape) size *= d;
    out.cells.resize((size_t)size, -1);
    if (size == 0 || plan.width == 0) return true;

    for (int64_t idx = 0; idx < size; ++idx) {
        int64_t cur = idx;
        for (Py_ssize_t si = (Py_ssize_t)plan.slices.size() - 1; si >= 0; --si) {
            const auto& sl = plan.slices[(size_t)si];
            int64_t mapped = 0, stride = 1, f = cur;
            for (Py_ssize_t d = (Py_ssize_t)sl.inner_shape.size() - 1; d >= 0; --d) {
                const auto& rg = sl.ranges[(size_t)d];
                int64_t coord;
                if (rg.len == 1) {
                    coord = rg.start;
                } else {
                    int64_t rem = f % rg.len;
                    f /= rg.len;
                    coord = rg.start + rem * rg.step;
                }
                mapped += coord * stride;
                stride *= sl.inner_shape[(size_t)d];
            }
            cur = mapped;
        }
        int64_t row = cur / plan.width;
        int64_t col = cur % plan.width;
        if (!plan.literal.is_literal) {
            if (row != 0) {
                raise_fail_arg("mesh", tid_str + ": SingleTensorStorageMesh covers tensor row != 0");
                return false;
            }
            out.cells[(size_t)idx] = col;
        } else {
            int64_t rank = 0;
            if (plan.literal.lookup(col, rank)) {
                int64_t slot = row * plan.width + rank;
                if (slot >= 0) {
                    if (slot / plan.width != 0) {
                        raise_fail_arg("mesh", tid_str + ": SingleTensorStorageMesh covers tensor row != 0");
                        return false;
                    }
                    out.cells[(size_t)idx] = slot % plan.width;
                }
            }
        }
    }
    return true;
}

// Fast O(1) recognizer for standard 1D ArrangedMesh(W) & 2D/reshaped (1, W) meshes!
// Avoids allocating vector<int64_t>(W) for EVERY tensor when W=32 and N=155,000!
enum class FastMeshKind { NONE, COMPUTE_ARRANGED_1D, STORAGE_ARRANGED_2D, STORAGE_ARRANGED_1D_RESHAPED };

static FastMeshKind recognize_fast_arranged_mesh(PyObject* mesh, int64_t& w_out, std::vector<int64_t>& shape_out) {
    if (is_exact(mesh, G.ArrangedMesh)) {
        PyObject* sz = get_dc_attr(mesh, G.k_size);
        if (!sz) { PyErr_Clear(); return FastMeshKind::NONE; }
        bool is_ws = is_exact(sz, G.WorldSize);
        PyObject* v = is_ws ? PyObject_GetAttr(sz, G.k_value) : nullptr;
        Py_DECREF(sz);
        if (v) {
            int64_t w = 0;
            bool ok = as_int64(v, w);
            Py_DECREF(v);
            if (ok && w >= 0) {
                w_out = w;
                shape_out = {w};
                return FastMeshKind::COMPUTE_ARRANGED_1D;
            }
        } else if (PyErr_Occurred()) PyErr_Clear();
        return FastMeshKind::NONE;
    }
    if (is_exact(mesh, G.SlotOuterProductMesh)) {
        PyObject* ts = get_dc_attr(mesh, G.k_tensor_slots);
        PyObject* cs = get_dc_attr(mesh, G.k_content_slots);
        if (!ts || !cs) {
            Py_XDECREF(ts); Py_XDECREF(cs);
            PyErr_Clear();
            return FastMeshKind::NONE;
        }
        bool ok_ar = is_exact(ts, G.ArrangedMesh) && is_exact(cs, G.ArrangedMesh);
        PyObject* tsz = ok_ar ? get_dc_attr(ts, G.k_size) : nullptr;
        PyObject* csz = ok_ar ? get_dc_attr(cs, G.k_size) : nullptr;
        Py_DECREF(ts); Py_DECREF(cs);
        if (tsz && csz && is_exact(tsz, G.ConstantOne) && is_exact(csz, G.WorldSize)) {
            PyObject* tv = PyObject_GetAttr(tsz, G.k_value);
            PyObject* cv = PyObject_GetAttr(csz, G.k_value);
            Py_DECREF(tsz); Py_DECREF(csz);
            if (tv && cv) {
                int64_t r = 0, w = 0;
                bool ok = as_int64(tv, r) && as_int64(cv, w);
                Py_DECREF(tv); Py_DECREF(cv);
                if (ok && r == 1 && w >= 0) {
                    w_out = w;
                    shape_out = {1, w};
                    return FastMeshKind::STORAGE_ARRANGED_2D;
                }
            } else {
                Py_XDECREF(tv); Py_XDECREF(cv);
                if (PyErr_Occurred()) PyErr_Clear();
            }
            return FastMeshKind::NONE;
        }
        Py_XDECREF(tsz); Py_XDECREF(csz);
        if (PyErr_Occurred()) PyErr_Clear();
        return FastMeshKind::NONE;
    }
    if (is_exact(mesh, G.ReshapedMesh)) {
        PyObject* under = get_dc_attr(mesh, G.k_underlying_mesh);
        PyObject* sh = get_dc_attr(mesh, G.k_shape);
        if (!under || !sh) {
            Py_XDECREF(under); Py_XDECREF(sh);
            if (PyErr_Occurred()) PyErr_Clear();
            return FastMeshKind::NONE;
        }
        FastMeshKind res = FastMeshKind::NONE;
        if (PyList_CheckExact(sh) && PyList_GET_SIZE(sh) == 1) {
            int64_t req_w = 0;
            if (as_int64_strict(PyList_GET_ITEM(sh, 0), req_w) && req_w >= 0) {
                int64_t inner_w = 0;
                std::vector<int64_t> dummy;
                if (recognize_fast_arranged_mesh(under, inner_w, dummy) == FastMeshKind::STORAGE_ARRANGED_2D &&
                    inner_w == req_w) {
                    w_out = req_w;
                    shape_out = {req_w};
                    res = FastMeshKind::STORAGE_ARRANGED_1D_RESHAPED;
                }
            }
        }
        Py_DECREF(under); Py_DECREF(sh);
        return res;
    }
    return FastMeshKind::NONE;
}

static inline void chunk_cpp(int64_t n, int64_t parts, int64_t idx, int64_t& s, int64_t& e) {
    int64_t c = n ? (n + parts - 1) / parts : 0;
    s = idx * c;
    if (s > n) s = n;
    e = s + c;
    if (e > n) e = n;
}

struct PlacementInfo {
    int kind;  // 0=Replicate, 1=Shard, 2=Partial
    int64_t axis;
};

static bool extract_placements(PyObject* pl_obj, std::vector<PlacementInfo>& out, bool conn = false) {
    PyObject* fast = PySequence_Fast(pl_obj, "placements must be sequence");
    if (!fast) return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    out.resize((size_t)n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* p = PySequence_Fast_GET_ITEM(fast, i);
        if (is_exact(p, G.Replicate)) {
            out[(size_t)i] = {0, 0};
        } else if (is_exact(p, G.Shard)) {
            PyObject* ax = get_dc_attr(p, G.k_axis);
            if (!ax) {
                Py_DECREF(fast);
                return false;
            }
            int64_t axis = 0;
            bool ok = as_int64(ax, axis);
            Py_DECREF(ax);
            if (!ok) {
                Py_DECREF(fast);
                PyErr_SetString(PyExc_TypeError, "Shard.axis must be int");
                return false;
            }
            out[(size_t)i] = {1, axis};
        } else if (is_exact(p, G.Partial)) {
            out[(size_t)i] = {2, 0};
        } else {
            Py_DECREF(fast);
            raise_fail_arg_ex("placements", std::string("unknown placement ") + Py_TYPE(p)->tp_name, conn);
            return false;
        }
    }
    Py_DECREF(fast);
    return true;
}

static bool compute_box_at(const std::vector<PlacementInfo>& pls,
                           const std::vector<int64_t>& shape,
                           const std::vector<int64_t>& mesh_shape,
                           const std::vector<int64_t>& coords,
                           std::vector<int64_t>& lo,
                           std::vector<int64_t>& hi,
                           bool conn = false) {
    if (pls.size() != mesh_shape.size()) {
        raise_fail_arg_ex("placements",
                          std::to_string(pls.size()) + " placements for mesh ndim " + std::to_string(mesh_shape.size()),
                          conn);
        return false;
    }
    lo.assign(shape.size(), 0);
    hi = shape;
    for (size_t d = 0; d < pls.size(); ++d) {
        if (pls[d].kind == 2) {
            raise_fail_arg_ex("placements", "Partial placement is not persistable", conn);
            return false;
        }
        if (pls[d].kind == 1) {
            int64_t ax = pls[d].axis;
            if (ax < 0 || (size_t)ax >= shape.size()) {
                raise_fail_arg_ex("placements", "Shard axis " + std::to_string(ax) + " out of range", conn);
                return false;
            }
            int64_t s = 0, e = 0;
            chunk_cpp(hi[(size_t)ax] - lo[(size_t)ax], mesh_shape[d], coords[d], s, e);
            int64_t old_lo = lo[(size_t)ax];
            lo[(size_t)ax] = old_lo + s;
            hi[(size_t)ax] = old_lo + e;
        }
    }
    return true;
}

static PyObject* make_int_tuple(const std::vector<int64_t>& vec) {
    PyObject* tup = PyTuple_New((Py_ssize_t)vec.size());
    if (!tup) return nullptr;
    for (size_t i = 0; i < vec.size(); ++i) {
        PyObject* v = PyLong_FromLongLong(vec[i]);
        if (!v) {
            Py_DECREF(tup);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, (Py_ssize_t)i, v);
    }
    return tup;
}

static PyObject* make_box_raw_cls(PyTypeObject* btp,
                                    PyObject* shape_tup,
                                    PyObject* lo_tup,
                                    PyObject* hi_tup) {
    PyObject* res = btp->tp_alloc(btp, 0);
    if (!res) return nullptr;
    if (PyObject_GenericSetAttr(res, G.k_shape, shape_tup) < 0 ||
        PyObject_GenericSetAttr(res, G.k_lo, lo_tup) < 0 ||
        PyObject_GenericSetAttr(res, G.k_hi, hi_tup) < 0) {
        Py_DECREF(res);
        return nullptr;
    }
    return res;
}

static PyObject* make_box_raw(PyObject* shape_tup,
                              const std::vector<int64_t>& lo,
                              const std::vector<int64_t>& hi) {
    PyObject* lo_tup = make_int_tuple(lo);
    PyObject* hi_tup = make_int_tuple(hi);
    if (!lo_tup || !hi_tup) {
        Py_XDECREF(lo_tup);
        Py_XDECREF(hi_tup);
        return nullptr;
    }
    PyObject* res = make_box_raw_cls((PyTypeObject*)G.BoxStridedCls, shape_tup, lo_tup, hi_tup);
    Py_DECREF(lo_tup);
    Py_DECREF(hi_tup);
    return res;
}

static PyObject* make_ownership_raw(PyObject* shape_tup,
                                    const std::vector<int64_t>& lo,
                                    const std::vector<int64_t>& hi) {
    PyObject* lo_tup = make_int_tuple(lo);
    PyObject* hi_tup = make_int_tuple(hi);
    PyObject* box_arg = (lo_tup && hi_tup) ? PyTuple_New(3) : nullptr;
    if (!box_arg) {
        Py_XDECREF(lo_tup);
        Py_XDECREF(hi_tup);
        return nullptr;
    }
    Py_INCREF(shape_tup);
    PyTuple_SET_ITEM(box_arg, 0, shape_tup);
    PyTuple_SET_ITEM(box_arg, 1, lo_tup);
    PyTuple_SET_ITEM(box_arg, 2, hi_tup);

    PyTypeObject* otp = (PyTypeObject*)G.OwnershipCls;
    PyObject* res = otp->tp_alloc(otp, 0);
    if (!res) {
        Py_DECREF(box_arg);
        return nullptr;
    }
    if (PyObject_GenericSetAttr(res, G.k_box, box_arg) < 0 ||
        PyObject_GenericSetAttr(res, G.k_intervals_cache, Py_None) < 0) {
        Py_DECREF(res);
        Py_DECREF(box_arg);
        return nullptr;
    }
    Py_DECREF(box_arg);
    return res;
}

static PyObject* make_box_fast(PyObject* shape_tup,
                               const std::vector<int64_t>& lo,
                               const std::vector<int64_t>& hi) {
    return make_box_raw(shape_tup, lo, hi);
}

static PyObject* make_pos_raw(PyObject* tid, PyObject* rank_o) {
    PyObject* argv[2] = {tid, rank_o};
    return PyObject_Vectorcall(G.TensorComponentPos, argv, 2, nullptr);
}

static PyObject* make_core_slot_raw(PyObject* SlotCls, PyObject* pos, PyObject* order_o,
                                    PyObject* box_o, PyObject* isz_o, PyObject* off_o, PyObject* nb_o) {
    PyTypeObject* stp = (PyTypeObject*)SlotCls;
    PyObject* res = stp->tp_alloc(stp, 0);
    if (!res) return nullptr;
    if (PyObject_GenericSetAttr(res, G.k_pos, pos) < 0 ||
        PyObject_GenericSetAttr(res, G.k_tensor_order, order_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_box, box_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_itemsize, isz_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_contiguous_payload_offset, off_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_nbytes, nb_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_intervals_cache, Py_None) < 0) {
        Py_DECREF(res);
        return nullptr;
    }
    return res;
}

static PyObject* make_conn_slot_raw(PyObject* SlotCls, PyObject* pos, PyObject* order_o,
                                    PyObject* own_o, PyObject* isz_o, PyObject* off_o) {
    PyTypeObject* stp = (PyTypeObject*)SlotCls;
    PyObject* res = stp->tp_alloc(stp, 0);
    if (!res) return nullptr;
    if (PyObject_GenericSetAttr(res, G.k_pos, pos) < 0 ||
        PyObject_GenericSetAttr(res, G.k_tensor_order, order_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_ownership, own_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_itemsize, isz_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_contiguous_payload_offset, off_o) < 0) {
        Py_DECREF(res);
        return nullptr;
    }
    return res;
}

static PyObject* make_core_file_raw(PyObject* FileCls, PyObject* path_o, PyObject* leader_o,
                                    PyObject*& out_slots) {
    out_slots = PyList_New(0);
    if (!out_slots) return nullptr;
    PyTypeObject* ftp = (PyTypeObject*)FileCls;
    PyObject* res = ftp->tp_alloc(ftp, 0);
    if (!res) {
        Py_DECREF(out_slots);
        out_slots = nullptr;
        return nullptr;
    }
    if (PyObject_GenericSetAttr(res, G.k_path, path_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_leader, leader_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_slots, out_slots) < 0 ||
        PyObject_GenericSetAttr(res, G.k_payload_size_cache, Py_None) < 0) {
        Py_DECREF(res);
        Py_DECREF(out_slots);
        out_slots = nullptr;
        return nullptr;
    }
    return res;
}

static PyObject* make_conn_file_raw(PyObject* FileCls, PyObject* path_o, PyObject* leader_o) {
    PyObject* slots_l = PyList_New(0);
    PyObject* starts_l = slots_l ? PyList_New(0) : nullptr;
    PyObject* zero_o = starts_l ? PyLong_FromLongLong(0) : nullptr;
    if (!zero_o) {
        Py_XDECREF(slots_l);
        Py_XDECREF(starts_l);
        return nullptr;
    }
    PyTypeObject* ftp = (PyTypeObject*)FileCls;
    PyObject* res = ftp->tp_alloc(ftp, 0);
    if (!res ||
        PyObject_GenericSetAttr(res, G.k_path, path_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_leader, leader_o) < 0 ||
        PyObject_GenericSetAttr(res, G.k_slots, slots_l) < 0 ||
        PyObject_GenericSetAttr(res, G.k_starts, starts_l) < 0 ||
        PyObject_GenericSetAttr(res, G.k_size, zero_o) < 0) {
        Py_XDECREF(res);
        Py_DECREF(slots_l);
        Py_DECREF(starts_l);
        Py_DECREF(zero_o);
        return nullptr;
    }
    Py_DECREF(slots_l);
    Py_DECREF(starts_l);
    Py_DECREF(zero_o);
    return res;
}

static PyObject* make_slice_raw(PyObject* SliceCls, PyObject* start_o, PyObject* stop_o) {
    PyObject* argv[3] = {start_o, stop_o, Py_None};
    return PyObject_Vectorcall(SliceCls, argv, 3, nullptr);
}

static PyObject* make_sliced_mesh_raw(PyObject* SlicedMeshCls, PyObject* base_o, PyObject* slices_list) {
    PyObject* argv[2] = {base_o, slices_list};
    return PyObject_Vectorcall(SlicedMeshCls, argv, 2, nullptr);
}

static PyObject* make_range_compute_raw(PyObject* tid, PyObject* off_o, PyObject* sz_o) {
    PyObject* argv[3] = {tid, off_o, sz_o};
    return PyObject_Vectorcall(G.RangeFromComputeView, argv, 3, nullptr);
}

static PyObject* make_range_storage_raw(PyObject* path, PyObject* off_o, PyObject* sz_o) {
    PyObject* argv[3] = {path, off_o, sz_o};
    return PyObject_Vectorcall(G.RangeFromStorageView, argv, 3, nullptr);
}

static PyObject* py_box_intersect(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    PyObject* a = args[0];
    PyObject* b = args[1];
    PyTypeObject* tp = Py_TYPE(a);
    if (Py_TYPE(b) != tp || (G.BoxStridedCls && (PyObject*)tp != G.BoxStridedCls)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    PyObject* sh_a = PyObject_GetAttr(a, G.k_shape);
    PyObject* lo_a = PyObject_GetAttr(a, G.k_lo);
    PyObject* hi_a = PyObject_GetAttr(a, G.k_hi);
    PyObject* lo_b = PyObject_GetAttr(b, G.k_lo);
    PyObject* hi_b = PyObject_GetAttr(b, G.k_hi);
    if (!sh_a || !lo_a || !hi_a || !lo_b || !hi_b) {
        Py_XDECREF(sh_a); Py_XDECREF(lo_a); Py_XDECREF(hi_a);
        Py_XDECREF(lo_b); Py_XDECREF(hi_b);
        return nullptr;
    }
    if (!PyTuple_CheckExact(sh_a) || !PyTuple_CheckExact(lo_a) || !PyTuple_CheckExact(hi_a) ||
        !PyTuple_CheckExact(lo_b) || !PyTuple_CheckExact(hi_b)) {
        Py_DECREF(sh_a); Py_DECREF(lo_a); Py_DECREF(hi_a); Py_DECREF(lo_b); Py_DECREF(hi_b);
        Py_RETURN_NOTIMPLEMENTED;
    }
    Py_ssize_t ndim = PyTuple_GET_SIZE(lo_a);
    if (PyTuple_GET_SIZE(lo_b) != ndim || PyTuple_GET_SIZE(hi_a) != ndim || PyTuple_GET_SIZE(hi_b) != ndim) {
        Py_DECREF(sh_a); Py_DECREF(lo_a); Py_DECREF(hi_a); Py_DECREF(lo_b); Py_DECREF(hi_b);
        Py_RETURN_NOTIMPLEMENTED;
    }
    int64_t lo_s[8], hi_s[8];
    std::vector<int64_t> lo_v, hi_v;
    int64_t* lo_p = lo_s;
    int64_t* hi_p = hi_s;
    if (ndim > 8) {
        lo_v.resize((size_t)ndim);
        hi_v.resize((size_t)ndim);
        lo_p = lo_v.data();
        hi_p = hi_v.data();
    }
    for (Py_ssize_t d = 0; d < ndim; ++d) {
        int64_t la = 0, lb = 0, ha = 0, hb = 0;
        if (!as_int64(PyTuple_GET_ITEM(lo_a, d), la) ||
            !as_int64(PyTuple_GET_ITEM(lo_b, d), lb) ||
            !as_int64(PyTuple_GET_ITEM(hi_a, d), ha) ||
            !as_int64(PyTuple_GET_ITEM(hi_b, d), hb)) {
            Py_DECREF(sh_a); Py_DECREF(lo_a); Py_DECREF(hi_a); Py_DECREF(lo_b); Py_DECREF(hi_b);
            Py_RETURN_NOTIMPLEMENTED;
        }
        int64_t nl = la > lb ? la : lb;
        int64_t nh = ha < hb ? ha : hb;
        if (nl >= nh) {
            Py_DECREF(sh_a); Py_DECREF(lo_a); Py_DECREF(hi_a); Py_DECREF(lo_b); Py_DECREF(hi_b);
            Py_RETURN_NONE;
        }
        lo_p[d] = nl;
        hi_p[d] = nh;
    }
    Py_DECREF(lo_a); Py_DECREF(hi_a); Py_DECREF(lo_b); Py_DECREF(hi_b);
    PyObject* lo_tup = PyTuple_New(ndim);
    PyObject* hi_tup = lo_tup ? PyTuple_New(ndim) : nullptr;
    if (!lo_tup || !hi_tup) {
        Py_XDECREF(lo_tup); Py_XDECREF(hi_tup);
        Py_DECREF(sh_a);
        return nullptr;
    }
    for (Py_ssize_t d = 0; d < ndim; ++d) {
        PyObject* lv = PyLong_FromLongLong(lo_p[d]);
        PyObject* hv = lv ? PyLong_FromLongLong(hi_p[d]) : nullptr;
        if (!hv) {
            Py_XDECREF(lv);
            Py_DECREF(lo_tup); Py_DECREF(hi_tup); Py_DECREF(sh_a);
            return nullptr;
        }
        PyTuple_SET_ITEM(lo_tup, d, lv);
        PyTuple_SET_ITEM(hi_tup, d, hv);
    }
    PyObject* res = make_box_raw_cls(tp, sh_a, lo_tup, hi_tup);
    Py_DECREF(lo_tup);
    Py_DECREF(hi_tup);
    Py_DECREF(sh_a);
    return res;
}

static PyObject* unwrap_naive_owned(PyObject* nd, bool& needs_fallback) {
    needs_fallback = false;
    PyObject* dt = get_dc_attr(nd, G.k_d_tensor);
    if (!dt) return nullptr;
    while (is_exact(dt, G.ReshapedDTensor)) {
        PyObject* u = get_dc_attr(dt, G.k_underlying_d_tensor);
        Py_DECREF(dt);
        if (!u) {
            PyErr_Clear();
            needs_fallback = true;
            return nullptr;
        }
        dt = u;
    }
    if (!is_exact(dt, G.NaiveDTensor)) {
        Py_DECREF(dt);
        needs_fallback = true;
        return nullptr;
    }
    return dt;
}

// Compute storage_columns(nd) -> ({rank: Box}, disjoint_bool)
static PyObject* py_storage_columns(PyObject* /*self*/, PyObject* nd) {
    bool fb = false;
    PyObject* naive = unwrap_naive_owned(nd, fb);
    if (fb) Py_RETURN_NONE;
    if (!naive) return nullptr;

    PyObject* tid_obj = get_dc_attr(nd, G.k_global_tensor_id);
    PyObject* meta = get_dc_attr(naive, G.k_global_tensor_meta);
    PyObject* pl_obj = get_dc_attr(naive, G.k_placements);
    PyObject* mesh = get_dc_attr(naive, G.k_mesh);
    Py_DECREF(naive);
    if (!tid_obj || !meta || !pl_obj || !mesh) {
        Py_XDECREF(tid_obj);
        Py_XDECREF(meta);
        Py_XDECREF(pl_obj);
        Py_XDECREF(mesh);
        return nullptr;
    }
    PyObject* gshape_obj = get_dc_attr(meta, G.k_global_shape);
    Py_DECREF(meta);
    if (!gshape_obj) {
        Py_DECREF(tid_obj);
        Py_DECREF(pl_obj);
        Py_DECREF(mesh);
        return nullptr;
    }
    std::vector<int64_t> tshape;
    bool ok_sh = extract_int_seq(gshape_obj, "global_shape", tshape, true);
    Py_DECREF(gshape_obj);
    std::vector<PlacementInfo> pls;
    bool ok_pl = ok_sh && extract_placements(pl_obj, pls);
    Py_DECREF(pl_obj);
    if (!ok_pl) {
        Py_DECREF(tid_obj);
        Py_DECREF(mesh);
        return nullptr;
    }

    PyObject* shape_tup = make_int_tuple(tshape);
    if (!shape_tup) {
        Py_DECREF(tid_obj);
        Py_DECREF(mesh);
        return nullptr;
    }

    // Fast path for Arranged 1D reshaped (1, W) -> [W] or (1, W)
    int64_t fast_w = 0;
    std::vector<int64_t> fast_mshape;
    FastMeshKind fkind = recognize_fast_arranged_mesh(mesh, fast_w, fast_mshape);
    if (fkind == FastMeshKind::STORAGE_ARRANGED_2D ||
        fkind == FastMeshKind::STORAGE_ARRANGED_1D_RESHAPED) {
        Py_DECREF(mesh);
        Py_DECREF(tid_obj);
        PyObject* out_dict = PyDict_New();
        if (!out_dict) {
            Py_DECREF(shape_tup);
            return nullptr;
        }
        bool disjoint = true;
        if (fast_w > 1) {
            for (size_t d = 0; d < pls.size(); ++d) {
                if (fast_mshape[d] > 1 && pls[d].kind != 1) {
                    disjoint = false;
                }
            }
        }
        std::vector<int64_t> coords(fast_mshape.size(), 0);
        std::vector<int64_t> lo, hi;
        size_t rank_dim = fast_mshape.size() - 1;
        for (int64_t r = 0; r < fast_w; ++r) {
            coords[rank_dim] = r;
            if (!compute_box_at(pls, tshape, fast_mshape, coords, lo, hi)) {
                Py_DECREF(out_dict);
                Py_DECREF(shape_tup);
                return nullptr;
            }
            bool nonempty = true;
            for (size_t d = 0; d < tshape.size(); ++d) {
                if (hi[d] <= lo[d]) {
                    nonempty = false;
                    break;
                }
            }
            if (nonempty) {
                PyObject* r_obj = PyLong_FromLongLong(r);
                PyObject* box = make_box_fast(shape_tup, lo, hi);
                if (!r_obj || !box) {
                    Py_XDECREF(r_obj);
                    Py_XDECREF(box);
                    Py_DECREF(out_dict);
                    Py_DECREF(shape_tup);
                    return nullptr;
                }
                int rc = PyDict_SetItem(out_dict, r_obj, box);
                Py_DECREF(r_obj);
                Py_DECREF(box);
                if (rc < 0) {
                    Py_DECREF(out_dict);
                    Py_DECREF(shape_tup);
                    return nullptr;
                }
            }
        }
        Py_DECREF(shape_tup);
        if (PyDict_GET_SIZE(out_dict) <= 1) disjoint = true;
        PyObject* res = PyTuple_New(2);
        if (!res) {
            Py_DECREF(out_dict);
            return nullptr;
        }
        PyTuple_SET_ITEM(res, 0, out_dict);
        PyTuple_SET_ITEM(res, 1, PyBool_FromLong(disjoint ? 1 : 0));
        return res;
    }

    // General path
    ResolvedParticipantMesh rm;
    std::string tid_s = utf8_str(tid_obj);
    Py_DECREF(tid_obj);
    bool ok_m = eval_storage_participant_mesh(mesh, tid_s, rm);
    Py_DECREF(mesh);
    if (!ok_m) {
        Py_DECREF(shape_tup);
        return nullptr;
    }
    if (rm.needs_py_fallback) {
        Py_DECREF(shape_tup);
        Py_RETURN_NONE;
    }

    std::unordered_map<int64_t, int64_t> rank_pos;
    rank_pos.reserve(rm.cells.size());
    std::vector<int64_t> ranks;
    for (size_t idx = 0; idx < rm.cells.size(); ++idx) {
        int64_t rk = rm.cells[idx];
        if (rk >= 0) {
            auto [it, inserted] = rank_pos.emplace(rk, (int64_t)idx);
            if (!inserted) {
                // Count total appearances for accurate error msg
                int cnt = 0;
                for (int64_t x : rm.cells) if (x == rk) ++cnt;
                Py_DECREF(shape_tup);
                raise_fail_arg("mesh", "participant " + std::to_string(rk) +
                               " appears " + std::to_string(cnt) + " times in mesh");
                return nullptr;
            }
            ranks.push_back(rk);
        }
    }
    std::sort(ranks.begin(), ranks.end());

    PyObject* out_dict = PyDict_New();
    if (!out_dict) {
        Py_DECREF(shape_tup);
        return nullptr;
    }
    size_t nd_mesh = rm.shape.size();
    std::vector<int64_t> m_strides(nd_mesh, 1);
    for (Py_ssize_t d = (Py_ssize_t)nd_mesh - 2; d >= 0; --d) {
        m_strides[(size_t)d] = m_strides[(size_t)d + 1] * rm.shape[(size_t)d + 1];
    }
    std::vector<int64_t> coords(nd_mesh), lo, hi;
    for (int64_t rk : ranks) {
        int64_t rem = rank_pos[rk];
        for (size_t d = 0; d < nd_mesh; ++d) {
            coords[d] = rem / m_strides[d];
            rem %= m_strides[d];
        }
        if (!compute_box_at(pls, tshape, rm.shape, coords, lo, hi)) {
            Py_DECREF(out_dict);
            Py_DECREF(shape_tup);
            return nullptr;
        }
        bool nonempty = true;
        for (size_t d = 0; d < tshape.size(); ++d) {
            if (hi[d] <= lo[d]) {
                nonempty = false;
                break;
            }
        }
        if (nonempty) {
            PyObject* r_obj = PyLong_FromLongLong(rk);
            PyObject* box = make_box_fast(shape_tup, lo, hi);
            if (!r_obj || !box) {
                Py_XDECREF(r_obj);
                Py_XDECREF(box);
                Py_DECREF(out_dict);
                Py_DECREF(shape_tup);
                return nullptr;
            }
            int rc = PyDict_SetItem(out_dict, r_obj, box);
            Py_DECREF(r_obj);
            Py_DECREF(box);
            if (rc < 0) {
                Py_DECREF(out_dict);
                Py_DECREF(shape_tup);
                return nullptr;
            }
        }
    }
    Py_DECREF(shape_tup);

    bool disjoint = PyDict_GET_SIZE(out_dict) <= 1;
    if (!disjoint) {
        disjoint = true;
        for (size_t d = 0; d < pls.size(); ++d) {
            if (rm.shape[d] != 1 && pls[d].kind != 1) {
                disjoint = false;
                break;
            }
        }
    }
    PyObject* res = PyTuple_New(2);
    if (!res) {
        Py_DECREF(out_dict);
        return nullptr;
    }
    PyTuple_SET_ITEM(res, 0, out_dict);
    PyTuple_SET_ITEM(res, 1, PyBool_FromLong(disjoint ? 1 : 0));
    return res;
}

// Fast owned_box_fast(nd, side_is_compute, participant) -> (lo, hi) or None
// And is_designated_writer_fast(nd, rank, tensor_order) -> bool
static bool resolve_participant_coords(PyObject* nd, bool is_compute, int64_t participant,
                                       bool& found, bool& needs_fallback,
                                       std::vector<int64_t>& tshape,
                                       std::vector<PlacementInfo>& pls,
                                       std::vector<int64_t>& mshape,
                                       std::vector<int64_t>& coords) {
    found = false;
    needs_fallback = false;
    PyObject* naive = unwrap_naive_owned(nd, needs_fallback);
    if (needs_fallback) return true;
    if (!naive) return false;

    PyObject* meta = get_dc_attr(naive, G.k_global_tensor_meta);
    PyObject* pl_obj = get_dc_attr(naive, G.k_placements);
    PyObject* mesh = get_dc_attr(naive, G.k_mesh);
    Py_DECREF(naive);
    if (!meta || !pl_obj || !mesh) {
        Py_XDECREF(meta);
        Py_XDECREF(pl_obj);
        Py_XDECREF(mesh);
        return false;
    }
    PyObject* gshape_obj = get_dc_attr(meta, G.k_global_shape);
    Py_DECREF(meta);
    if (!gshape_obj) {
        Py_DECREF(pl_obj);
        Py_DECREF(mesh);
        return false;
    }
    bool ok_sh = extract_int_seq(gshape_obj, "global_shape", tshape, true);
    Py_DECREF(gshape_obj);
    bool ok_pl = ok_sh && extract_placements(pl_obj, pls);
    Py_DECREF(pl_obj);
    if (!ok_pl) {
        Py_DECREF(mesh);
        return false;
    }

    int64_t fast_w = 0;
    FastMeshKind fkind = recognize_fast_arranged_mesh(mesh, fast_w, mshape);
    if (is_compute && fkind == FastMeshKind::COMPUTE_ARRANGED_1D) {
        Py_DECREF(mesh);
        if (participant >= 0 && participant < fast_w) {
            found = true;
            coords = {participant};
        }
        return true;
    }
    if (!is_compute && (fkind == FastMeshKind::STORAGE_ARRANGED_2D ||
                        fkind == FastMeshKind::STORAGE_ARRANGED_1D_RESHAPED)) {
        Py_DECREF(mesh);
        if (participant >= 0 && participant < fast_w) {
            found = true;
            coords.assign(mshape.size(), 0);
            coords[mshape.size() - 1] = participant;
        }
        return true;
    }

    ResolvedParticipantMesh rm;
    bool ok_m = true;
    if (is_compute) {
        ok_m = eval_compute_mesh(mesh, rm);
    } else {
        PyObject* tid_obj = get_dc_attr(nd, G.k_global_tensor_id);
        if (!tid_obj) {
            Py_DECREF(mesh);
            return false;
        }
        std::string tid_s = utf8_str(tid_obj);
        Py_DECREF(tid_obj);
        ok_m = eval_storage_participant_mesh(mesh, tid_s, rm);
    }
    Py_DECREF(mesh);
    if (!ok_m) return false;
    if (rm.needs_py_fallback) {
        needs_fallback = true;
        return true;
    }
    mshape = std::move(rm.shape);
    Py_ssize_t hit = -1;
    int cnt = 0;
    for (size_t i = 0; i < rm.cells.size(); ++i) {
        if (rm.cells[i] == participant) {
            if (cnt == 0) hit = (Py_ssize_t)i;
            ++cnt;
        }
    }
    if (cnt > 1) {
        raise_fail_arg("mesh", "participant " + std::to_string(participant) +
                       " appears " + std::to_string(cnt) + " times in mesh");
        return false;
    }
    if (cnt == 1) {
        found = true;
        coords.resize(mshape.size());
        int64_t rem = (int64_t)hit;
        for (Py_ssize_t d = (Py_ssize_t)mshape.size() - 1; d >= 0; --d) {
            coords[(size_t)d] = rem % mshape[(size_t)d];
            rem /= mshape[(size_t)d];
        }
    }
    return true;
}

static PyObject* py_owned_geometry_or_intervals(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // args: (nd, side_str, participant, want_intervals_bool, want_designated_only_bool, tensor_order)
    // Returns: Sentinel "FALLBACK" (None) if unsupported -> No, return Py_NotImplemented on fallback so None means unowned!
    if (nargs < 4) return nullptr;
    PyObject* nd = args[0];
    const char* side_s = PyUnicode_AsUTF8(args[1]);
    if (!side_s) return nullptr;
    bool is_compute = (std::strcmp(side_s, "compute") == 0);
    int64_t participant = 0;
    if (!as_int64(args[2], participant)) {
        PyErr_SetString(PyExc_TypeError, "participant must be int");
        return nullptr;
    }
    bool want_intervals = PyObject_IsTrue(args[3]) == 1;
    bool check_designated = (nargs >= 5 && PyObject_IsTrue(args[4]) == 1);
    int64_t tensor_order = 0;
    if (nargs >= 6 && !as_int64(args[5], tensor_order)) {
        PyErr_SetString(PyExc_TypeError, "tensor_order must be int");
        return nullptr;
    }

    bool found = false, fb = false;
    std::vector<int64_t> tshape, mshape, coords;
    std::vector<PlacementInfo> pls;
    if (!resolve_participant_coords(nd, is_compute, participant, found, fb, tshape, pls, mshape, coords)) {
        return nullptr;
    }
    if (fb) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
    if (!found) {
        if (want_intervals) {
            Py_INCREF(G.empty_iv);
            return G.empty_iv;
        }
        Py_RETURN_NONE;
    }
    if (check_designated) {
        if (pls.size() != mshape.size()) {
            raise_fail_arg("placements", "placements do not match mesh");
            return nullptr;
        }
        for (size_t d = 0; d < pls.size(); ++d) {
            if (pls[d].kind == 2) {
                PyObject* tid_obj = get_dc_attr(nd, G.k_global_tensor_id);
                std::string prefix = tid_obj ? utf8_str(tid_obj) + ": " : "";
                Py_XDECREF(tid_obj);
                raise_fail_arg("placements", prefix + "Partial placement is not persistable");
                return nullptr;
            }
            if (pls[d].kind == 0 && mshape[d] > 1 && coords[d] != (tensor_order % mshape[d])) {
                if (want_intervals) {
                    Py_INCREF(G.empty_iv);
                    return G.empty_iv;
                }
                Py_RETURN_NONE;
            }
        }
    }
    std::vector<int64_t> lo, hi;
    if (!compute_box_at(pls, tshape, mshape, coords, lo, hi)) return nullptr;
    if (want_intervals) {
        std::vector<Interval> iv;
        cpp_box_to_intervals(tshape, lo, hi, iv);
        return make_intervals_ndarray(iv.data(), (Py_ssize_t)iv.size());
    }
    PyObject* shape_tup = make_int_tuple(tshape);
    if (!shape_tup) return nullptr;
    PyObject* box = make_box_fast(shape_tup, lo, hi);
    Py_DECREF(shape_tup);
    return box;
}

static PyObject* py_is_designated_writer(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) return nullptr;
    int64_t rank = 0, tensor_order = 0;
    if (!as_int64(args[1], rank) || !as_int64(args[2], tensor_order)) {
        PyErr_SetString(PyExc_TypeError, "rank and tensor_order must be int");
        return nullptr;
    }
    bool found = false, fb = false;
    std::vector<int64_t> tshape, mshape, coords;
    std::vector<PlacementInfo> pls;
    if (!resolve_participant_coords(args[0], true, rank, found, fb, tshape, pls, mshape, coords)) {
        return nullptr;
    }
    if (fb) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
    if (!found) Py_RETURN_FALSE;
    if (pls.size() != mshape.size()) {
        raise_fail_arg("placements", "placements do not match mesh");
        return nullptr;
    }
    for (size_t d = 0; d < pls.size(); ++d) {
        if (pls[d].kind == 2) {
            PyObject* tid_obj = get_dc_attr(args[0], G.k_global_tensor_id);
            std::string prefix = tid_obj ? utf8_str(tid_obj) + ": " : "";
            Py_XDECREF(tid_obj);
            raise_fail_arg("placements", prefix + "Partial placement is not persistable");
            return nullptr;
        }
        if (pls[d].kind == 0 && mshape[d] > 1 && coords[d] != (tensor_order % mshape[d])) {
            Py_RETURN_FALSE;
        }
    }
    Py_RETURN_TRUE;
}

static PyObject* py_participants_of(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    const char* side_s = PyUnicode_AsUTF8(args[1]);
    if (!side_s) return nullptr;
    bool is_compute = (std::strcmp(side_s, "compute") == 0);
    bool fb = false;
    PyObject* naive = unwrap_naive_owned(args[0], fb);
    if (fb) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
    if (!naive) return nullptr;
    PyObject* mesh = get_dc_attr(naive, G.k_mesh);
    Py_DECREF(naive);
    if (!mesh) return nullptr;
    int64_t fast_w = 0;
    std::vector<int64_t> mshape;
    FastMeshKind fkind = recognize_fast_arranged_mesh(mesh, fast_w, mshape);
    if ((is_compute && fkind == FastMeshKind::COMPUTE_ARRANGED_1D) ||
        (!is_compute && (fkind == FastMeshKind::STORAGE_ARRANGED_2D ||
                         fkind == FastMeshKind::STORAGE_ARRANGED_1D_RESHAPED))) {
        Py_DECREF(mesh);
        PyObject* out = PyList_New((Py_ssize_t)fast_w);
        if (!out) return nullptr;
        for (int64_t i = 0; i < fast_w; ++i) {
            PyObject* v = PyLong_FromLongLong(i);
            if (!v) {
                Py_DECREF(out);
                return nullptr;
            }
            PyList_SET_ITEM(out, (Py_ssize_t)i, v);
        }
        return out;
    }
    ResolvedParticipantMesh rm;
    bool ok = true;
    if (is_compute) {
        ok = eval_compute_mesh(mesh, rm);
    } else {
        PyObject* tid_obj = get_dc_attr(args[0], G.k_global_tensor_id);
        std::string tid_s = tid_obj ? utf8_str(tid_obj) : "";
        Py_XDECREF(tid_obj);
        ok = eval_storage_participant_mesh(mesh, tid_s, rm);
    }
    Py_DECREF(mesh);
    if (!ok) return nullptr;
    if (rm.needs_py_fallback) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
    std::vector<int64_t> ranks;
    ranks.reserve(rm.cells.size());
    for (int64_t x : rm.cells) {
        if (x >= 0) ranks.push_back(x);
    }
    std::sort(ranks.begin(), ranks.end());
    PyObject* out = PyList_New((Py_ssize_t)ranks.size());
    if (!out) return nullptr;
    for (size_t i = 0; i < ranks.size(); ++i) {
        PyObject* v = PyLong_FromLongLong(ranks[i]);
        if (!v) {
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, (Py_ssize_t)i, v);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 5. gdtensor_conn fast nonempty_columns + _cells_to_meshes rectangle builder
// ---------------------------------------------------------------------------

static PyObject* py_conn_nonempty_columns(PyObject* /*self*/, PyObject* nd) {
    if (!G.OwnershipCls) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
    bool fb = false;
    PyObject* naive = unwrap_naive_owned(nd, fb);
    if (fb) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
    if (!naive) return nullptr;

    PyObject* meta = get_dc_attr(naive, G.k_global_tensor_meta);
    PyObject* pl_obj = get_dc_attr(naive, G.k_placements);
    PyObject* mesh = get_dc_attr(naive, G.k_mesh);
    Py_DECREF(naive);
    if (!meta || !pl_obj || !mesh) {
        Py_XDECREF(meta);
        Py_XDECREF(pl_obj);
        Py_XDECREF(mesh);
        return nullptr;
    }
    PyObject* gshape_obj = get_dc_attr(meta, G.k_global_shape);
    Py_DECREF(meta);
    if (!gshape_obj) {
        Py_DECREF(pl_obj);
        Py_DECREF(mesh);
        return nullptr;
    }
    std::vector<int64_t> tshape;
    bool ok_sh = extract_int_seq(gshape_obj, "global_shape", tshape, true, true);
    Py_DECREF(gshape_obj);
    std::vector<PlacementInfo> pls;
    bool ok_pl = ok_sh && extract_placements(pl_obj, pls, true);
    Py_DECREF(pl_obj);
    if (!ok_pl) {
        Py_DECREF(mesh);
        return nullptr;
    }

    PyObject* shape_tup = make_int_tuple(tshape);
    if (!shape_tup) {
        Py_DECREF(mesh);
        return nullptr;
    }

    int64_t fast_w = 0;
    std::vector<int64_t> fast_mshape;
    FastMeshKind fkind = recognize_fast_arranged_mesh(mesh, fast_w, fast_mshape);
    if (fkind != FastMeshKind::NONE) {
        Py_DECREF(mesh);
        PyObject* out_dict = PyDict_New();
        if (!out_dict) {
            Py_DECREF(shape_tup);
            return nullptr;
        }
        std::vector<int64_t> coords(fast_mshape.size(), 0), lo, hi;
        size_t rdim = fast_mshape.size() - 1;
        for (int64_t r = 0; r < fast_w; ++r) {
            coords[rdim] = r;
            if (!compute_box_at(pls, tshape, fast_mshape, coords, lo, hi, true)) {
                Py_DECREF(out_dict);
                Py_DECREF(shape_tup);
                return nullptr;
            }
            bool nonempty = true;
            for (size_t d = 0; d < tshape.size(); ++d) {
                if (hi[d] <= lo[d]) {
                    nonempty = false;
                    break;
                }
            }
            if (nonempty) {
                PyObject* r_obj = PyLong_FromLongLong(r);
                PyObject* ownership = r_obj ? make_ownership_raw(shape_tup, lo, hi) : nullptr;
                if (!ownership) {
                    Py_XDECREF(r_obj);
                    Py_DECREF(out_dict);
                    Py_DECREF(shape_tup);
                    return nullptr;
                }
                int rc = PyDict_SetItem(out_dict, r_obj, ownership);
                Py_DECREF(r_obj);
                Py_DECREF(ownership);
                if (rc < 0) {
                    Py_DECREF(out_dict);
                    Py_DECREF(shape_tup);
                    return nullptr;
                }
            }
        }
        Py_DECREF(shape_tup);
        return out_dict;
    }

    Py_DECREF(mesh);
    Py_DECREF(shape_tup);
    Py_INCREF(Py_NotImplemented);
    return Py_NotImplemented;
}

struct RectTW {
    int64_t t0, t1, w0, w1;
};

static bool coalesce_cells_to_rects(PyObject* cells_list, std::vector<RectTW>& rects) {
    rects.clear();
    PyObject* fast = PySequence_Fast(cells_list, "cells must be a sequence");
    if (!fast) return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    std::vector<CellTW> cells;
    cells.reserve((size_t)n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 2) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_TypeError, "cell must be (int, int) tuple");
            return false;
        }
        int64_t t = 0, w = 0;
        if (!as_int64(PyTuple_GET_ITEM(item, 0), t) ||
            !as_int64(PyTuple_GET_ITEM(item, 1), w)) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_TypeError, "cell coordinates must be int");
            return false;
        }
        cells.push_back({t, w});
    }
    Py_DECREF(fast);
    if (cells.empty()) return true;

    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());

    struct Run {
        int64_t w0, w1;
        bool operator==(const Run& o) const { return w0 == o.w0 && w1 == o.w1; }
    };

    std::vector<std::pair<Run, int64_t>> open_runs;
    std::vector<std::pair<Run, int64_t>> next_open;

    size_t idx = 0;
    int64_t prev_t = -2;
    std::vector<Run> cur_runs;
    while (idx < cells.size()) {
        int64_t t = cells[idx].t;
        cur_runs.clear();
        int64_t start_w = cells[idx].w;
        int64_t prev_w = start_w;
        ++idx;
        while (idx < cells.size() && cells[idx].t == t) {
            int64_t w = cells[idx].w;
            if (w != prev_w + 1) {
                cur_runs.push_back({start_w, prev_w + 1});
                start_w = w;
            }
            prev_w = w;
            ++idx;
        }
        cur_runs.push_back({start_w, prev_w + 1});

        bool contiguous = (t == prev_t + 1);
        next_open.clear();
        if (!contiguous) {
            for (const auto& op : open_runs) {
                rects.push_back({op.second, prev_t + 1, op.first.w0, op.first.w1});
            }
            for (const auto& r : cur_runs) {
                next_open.push_back({r, t});
            }
        } else {
            size_t a = 0, b = 0;
            while (a < open_runs.size() && b < cur_runs.size()) {
                const Run& ra = open_runs[a].first;
                const Run& rb = cur_runs[b];
                if (ra == rb) {
                    next_open.push_back(open_runs[a]);
                    ++a;
                    ++b;
                } else if (ra.w0 < rb.w0 || (ra.w0 == rb.w0 && ra.w1 < rb.w1)) {
                    rects.push_back({open_runs[a].second, prev_t + 1, ra.w0, ra.w1});
                    ++a;
                } else {
                    next_open.push_back({rb, t});
                    ++b;
                }
            }
            while (a < open_runs.size()) {
                rects.push_back({open_runs[a].second, prev_t + 1,
                                 open_runs[a].first.w0, open_runs[a].first.w1});
                ++a;
            }
            while (b < cur_runs.size()) {
                next_open.push_back({cur_runs[b], t});
                ++b;
            }
        }
        open_runs.swap(next_open);
        prev_t = t;
    }
    for (const auto& op : open_runs) {
        rects.push_back({op.second, prev_t + 1, op.first.w0, op.first.w1});
    }
    std::sort(rects.begin(), rects.end(), [](const RectTW& a, const RectTW& b) {
        if (a.t0 != b.t0) return a.t0 < b.t0;
        if (a.t1 != b.t1) return a.t1 < b.t1;
        if (a.w0 != b.w0) return a.w0 < b.w0;
        return a.w1 < b.w1;
    });
    return true;
}

static PyObject* py_cells_to_rects(PyObject* /*self*/, PyObject* cells_list) {
    std::vector<RectTW> rects;
    if (!coalesce_cells_to_rects(cells_list, rects)) return nullptr;
    PyObject* out = PyList_New((Py_ssize_t)rects.size());
    if (!out) return nullptr;
    for (size_t i = 0; i < rects.size(); ++i) {
        PyObject* tup = PyTuple_New(4);
        if (!tup) {
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, 0, PyLong_FromLongLong(rects[i].t0));
        PyTuple_SET_ITEM(tup, 1, PyLong_FromLongLong(rects[i].t1));
        PyTuple_SET_ITEM(tup, 2, PyLong_FromLongLong(rects[i].w0));
        PyTuple_SET_ITEM(tup, 3, PyLong_FromLongLong(rects[i].w1));
        if (PyErr_Occurred()) {
            Py_DECREF(tup);
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, (Py_ssize_t)i, tup);
    }
    return out;
}

static PyObject* py_cells_to_meshes(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) return nullptr;
    PyObject* cells_list = args[0];
    PyObject* base = args[1];
    PyObject* SliceCls = args[2];
    PyObject* SlicedMeshCls = args[3];
    std::vector<RectTW> rects;
    if (!coalesce_cells_to_rects(cells_list, rects)) return nullptr;
    PyObject* out = PyList_New((Py_ssize_t)rects.size());
    if (!out) return nullptr;
    for (size_t i = 0; i < rects.size(); ++i) {
        PyObject* t0 = PyLong_FromLongLong(rects[i].t0);
        PyObject* t1 = t0 ? PyLong_FromLongLong(rects[i].t1) : nullptr;
        PyObject* w0 = t1 ? PyLong_FromLongLong(rects[i].w0) : nullptr;
        PyObject* w1 = w0 ? PyLong_FromLongLong(rects[i].w1) : nullptr;
        PyObject* s0 = w1 ? make_slice_raw(SliceCls, t0, t1) : nullptr;
        PyObject* s1 = s0 ? make_slice_raw(SliceCls, w0, w1) : nullptr;
        Py_XDECREF(t0); Py_XDECREF(t1); Py_XDECREF(w0); Py_XDECREF(w1);
        PyObject* sl = s1 ? PyList_New(2) : nullptr;
        if (!sl) {
            Py_XDECREF(s0); Py_XDECREF(s1);
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(sl, 0, s0);
        PyList_SET_ITEM(sl, 1, s1);
        PyObject* mesh = make_sliced_mesh_raw(SlicedMeshCls, base, sl);
        Py_DECREF(sl);
        if (!mesh) {
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, (Py_ssize_t)i, mesh);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 6. Fast unique_lists & build_payload_index list_cells
// ---------------------------------------------------------------------------

static bool validate_labels_values_cpp(PyObject* labels, bool conn = false) {
    PyObject* fast = PySequence_Fast(labels, "tensor_ids must be sequence");
    if (!fast) return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* x = PySequence_Fast_GET_ITEM(fast, i);
        if (!PyUnicode_Check(x) || PyUnicode_GET_LENGTH(x) == 0) {
            Py_DECREF(fast);
            raise_fail_arg_ex("tensor_ids", "labels must be non-empty strings", conn);
            return false;
        }
    }
    Py_DECREF(fast);
    return true;
}

// Evaluate all disjoint cells of DisjointStorageMeshList (returns sorted CellTW, or fallback flag)
static bool eval_disjoint_list_cells(PyObject* lst, std::vector<CellTW>& out_cells,
                                     bool& needs_fallback, bool enforce_unique_labels) {
    out_cells.clear();
    needs_fallback = false;
    PyObject* labels = get_dc_attr(lst, G.k_tensor_ids);
    PyObject* meshes = get_dc_attr(lst, G.k_disjoint_storage_mesh_list);
    if (!labels || !meshes) {
        Py_XDECREF(labels);
        Py_XDECREF(meshes);
        return false;
    }
    PyObject* fast_labels = PySequence_Fast(labels, "tensor_ids must be sequence");
    PyObject* fast_meshes = PySequence_Fast(meshes, "disjoint_storage_mesh_list must be sequence");
    Py_DECREF(labels);
    Py_DECREF(meshes);
    if (!fast_labels || !fast_meshes) {
        Py_XDECREF(fast_labels);
        Py_XDECREF(fast_meshes);
        return false;
    }
    Py_ssize_t n_labels = PySequence_Fast_GET_SIZE(fast_labels);
    Py_ssize_t n_meshes = PySequence_Fast_GET_SIZE(fast_meshes);

    std::vector<CellTW> mesh_cells;
    for (Py_ssize_t mi = 0; mi < n_meshes; ++mi) {
        PyObject* mesh = PySequence_Fast_GET_ITEM(fast_meshes, mi);
        // Check is_multi_tensors_storage_mesh(mesh) with owned refs
        PyObject* cur = mesh;
        Py_INCREF(cur);
        while (!is_exact(cur, G.SlotOuterProductMesh)) {
            if (!is_exact(cur, G.ReshapedMesh) && !is_exact(cur, G.SlicedMesh)) {
                std::string m = std::string(Py_TYPE(cur)->tp_name) + " is not a StorageMesh branch";
                Py_DECREF(cur);
                Py_DECREF(fast_labels);
                Py_DECREF(fast_meshes);
                raise_fail_arg("mesh", m);
                return false;
            }
            PyObject* next_cur = get_dc_attr(cur, G.k_underlying_mesh);
            Py_DECREF(cur);
            if (!next_cur) {
                PyErr_Clear();
                Py_DECREF(fast_labels);
                Py_DECREF(fast_meshes);
                needs_fallback = true;
                return true;
            }
            cur = next_cur;
        }
        PyObject* ts = get_dc_attr(cur, G.k_tensor_slots);
        Py_DECREF(cur);
        PyObject* tsz = ts ? get_dc_attr(ts, G.k_size) : nullptr;
        Py_XDECREF(ts);
        bool is_tc = tsz && is_exact(tsz, G.TensorCount);
        Py_XDECREF(tsz);
        if (PyErr_Occurred()) {
            PyErr_Clear();
            Py_DECREF(fast_labels);
            Py_DECREF(fast_meshes);
            needs_fallback = true;
            return true;
        }
        if (!is_tc) {
            Py_DECREF(fast_labels);
            Py_DECREF(fast_meshes);
            raise_fail_arg("disjoint_storage_mesh_list", "list holds MultiTensorsStorageMesh only");
            return false;
        }
        bool fb = false;
        if (!eval_storage_mesh_cells(mesh, mesh_cells, fb)) {
            Py_DECREF(fast_labels);
            Py_DECREF(fast_meshes);
            return false;
        }
        if (fb) {
            Py_DECREF(fast_labels);
            Py_DECREF(fast_meshes);
            needs_fallback = true;
            return true;
        }
        // Deduplicate within single mesh cleanly (storage_mesh_cells returns a set)
        std::sort(mesh_cells.begin(), mesh_cells.end());
        mesh_cells.erase(std::unique(mesh_cells.begin(), mesh_cells.end()), mesh_cells.end());
        for (const auto& c : mesh_cells) {
            if (c.t >= n_labels) {
                Py_DECREF(fast_labels);
                Py_DECREF(fast_meshes);
                raise_fail_arg("tensor_ids", "row " + std::to_string(c.t) + " has no label");
                return false;
            }
        }
        out_cells.insert(out_cells.end(), mesh_cells.begin(), mesh_cells.end());
    }

    // Check labels non-empty strings & optionally unique
    std::unordered_set<PyObject*> seen_lbl_ptrs;
    std::unordered_set<std::string> seen_lbls;
    if (enforce_unique_labels) seen_lbls.reserve((size_t)n_labels);
    for (Py_ssize_t i = 0; i < n_labels; ++i) {
        PyObject* x = PySequence_Fast_GET_ITEM(fast_labels, i);
        if (!PyUnicode_Check(x) || PyUnicode_GET_LENGTH(x) == 0) {
            Py_DECREF(fast_labels);
            Py_DECREF(fast_meshes);
            raise_fail_arg("tensor_ids", "labels must be non-empty strings");
            return false;
        }
        if (enforce_unique_labels) {
            if (seen_lbl_ptrs.insert(x).second) {
                std::string s = utf8_str(x);
                if (!seen_lbls.insert(std::move(s)).second) {
                    Py_DECREF(fast_labels);
                    Py_DECREF(fast_meshes);
                    raise_fail_arg("tensor_ids", "labels must be unique");
                    return false;
                }
            } else {
                // Identical PyObject* string used twice is definitely duplicate
                Py_DECREF(fast_labels);
                Py_DECREF(fast_meshes);
                raise_fail_arg("tensor_ids", "labels must be unique");
                return false;
            }
        }
    }
    Py_DECREF(fast_labels);
    Py_DECREF(fast_meshes);

    // Check inter-mesh overlap across all collected mesh_cells
    std::sort(out_cells.begin(), out_cells.end());
    for (size_t i = 1; i < out_cells.size(); ++i) {
        if (out_cells[i] == out_cells[i - 1]) {
            raise_fail_arg("disjoint_storage_mesh_list", "meshes inside one list overlap");
            return false;
        }
    }
    return true;
}

static PyObject* cpp_leader_pos_impl(PyObject* lst, bool& needs_fallback) {
    std::vector<CellTW> cells;
    if (!eval_disjoint_list_cells(lst, cells, needs_fallback, true)) return nullptr;
    if (needs_fallback) return nullptr;
    if (cells.empty()) {
        raise_fail_arg("disjoint_storage_meshes", "empty DisjointStorageMeshList has no leader");
        return nullptr;
    }
    PyObject* labels = get_dc_attr(lst, G.k_tensor_ids);
    if (!labels) return nullptr;
    PyObject* fast_labels = PySequence_Fast(labels, "tensor_ids");
    Py_DECREF(labels);
    if (!fast_labels) return nullptr;
    Py_ssize_t t = (Py_ssize_t)cells[0].t;
    if (t < 0 || t >= PySequence_Fast_GET_SIZE(fast_labels)) {
        Py_DECREF(fast_labels);
        raise_fail_arg("tensor_ids", "row " + std::to_string(cells[0].t) + " has no tensor_ids label");
        return nullptr;
    }
    PyObject* tid = PySequence_Fast_GET_ITEM(fast_labels, t);
    PyObject* w_o = PyLong_FromLongLong(cells[0].w);
    PyObject* pos = w_o ? make_pos_raw(tid, w_o) : nullptr;
    Py_XDECREF(w_o);
    Py_DECREF(fast_labels);
    return pos;
}

static PyObject* py_leader_pos(PyObject* /*self*/, PyObject* lst) {
    bool fb = false;
    PyObject* pos = cpp_leader_pos_impl(lst, fb);
    if (fb) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
    return pos;
}

static PyObject* py_list_cells(PyObject* /*self*/, PyObject* lst) {
    std::vector<CellTW> cells;
    bool fb = false;
    if (!eval_disjoint_list_cells(lst, cells, fb, true)) return nullptr;
    if (fb) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
    PyObject* out = PyList_New((Py_ssize_t)cells.size());
    if (!out) return nullptr;
    for (size_t i = 0; i < cells.size(); ++i) {
        PyObject* t_obj = PyLong_FromLongLong(cells[i].t);
        PyObject* w_obj = PyLong_FromLongLong(cells[i].w);
        if (!t_obj || !w_obj) {
            Py_XDECREF(t_obj);
            Py_XDECREF(w_obj);
            Py_DECREF(out);
            return nullptr;
        }
        PyObject* tup = PyTuple_New(2);
        if (!tup) {
            Py_DECREF(t_obj);
            Py_DECREF(w_obj);
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, 0, t_obj);
        PyTuple_SET_ITEM(tup, 1, w_obj);
        PyList_SET_ITEM(out, (Py_ssize_t)i, tup);
    }
    return out;
}

// Fast grouped_lists: deduplicates by PyObject* identity FIRST, then calls PyDict_SetItem
// once per distinct id(lst) (invoking __hash__ once per unique instance id, matching test_setup_scaling.py!).
static PyObject* py_grouped_lists(PyObject* /*self*/, PyObject* layout) {
    PyObject* entries = get_dc_attr(layout, G.k_tensor_entries);
    if (!entries) return nullptr;
    if (!PyDict_Check(entries)) {
        Py_DECREF(entries);
        PyErr_SetString(PyExc_TypeError, "tensor_entries must be dict");
        return nullptr;
    }
    struct PtrGroup {
        PyObject* lst;
        std::vector<PyObject*> positions;
    };
    std::unordered_map<PyObject*, size_t> ptr_to_idx;
    std::vector<PtrGroup> ptr_groups;
    PyObject* pos = nullptr;
    PyObject* lst = nullptr;
    Py_ssize_t dpos = 0;
    while (PyDict_Next(entries, &dpos, &pos, &lst)) {
        auto [it, inserted] = ptr_to_idx.emplace(lst, ptr_groups.size());
        if (inserted) {
            ptr_groups.push_back({lst, {pos}});
        } else {
            ptr_groups[it->second].positions.push_back(pos);
        }
    }

    PyObject* by_value = PyDict_New();
    if (!by_value) {
        Py_DECREF(entries);
        return nullptr;
    }
    std::vector<PyObject*> groups_out;
    for (auto& pg : ptr_groups) {
        PyObject* labels = get_dc_attr(pg.lst, G.k_tensor_ids);
        if (!labels) {
            Py_DECREF(by_value);
            Py_DECREF(entries);
            return nullptr;
        }
        bool ok_lbl = validate_labels_values_cpp(labels);
        Py_DECREF(labels);
        if (!ok_lbl) {
            Py_DECREF(by_value);
            Py_DECREF(entries);
            return nullptr;
        }
        // Lookup pg.lst by value in by_value using PyDict_SetDefault (hashes ONCE per unique id!)
        PyObject* pos_list = PyList_New((Py_ssize_t)pg.positions.size());
        if (!pos_list) {
            Py_DECREF(by_value);
            Py_DECREF(entries);
            return nullptr;
        }
        for (size_t i = 0; i < pg.positions.size(); ++i) {
            Py_INCREF(pg.positions[i]);
            PyList_SET_ITEM(pos_list, (Py_ssize_t)i, pg.positions[i]);
        }
        PyObject* pair = PyTuple_New(2);
        if (!pair) {
            Py_DECREF(pos_list);
            Py_DECREF(by_value);
            Py_DECREF(entries);
            return nullptr;
        }
        Py_INCREF(pg.lst);
        PyTuple_SET_ITEM(pair, 0, pg.lst);
        PyTuple_SET_ITEM(pair, 1, pos_list);
        PyObject* existing = PyDict_SetDefault(by_value, pg.lst, pair);
        if (existing == nullptr) {
            Py_DECREF(pair);
            Py_DECREF(by_value);
            Py_DECREF(entries);
            return nullptr;
        }
        if (existing == pair) {
            Py_DECREF(pair);
            groups_out.push_back(existing);  // borrowed via by_value
        } else {
            Py_DECREF(pair);
            PyObject* ex_list = PyTuple_GET_ITEM(existing, 1);
            for (PyObject* p : pg.positions) {
                if (PyList_Append(ex_list, p) < 0) {
                    Py_DECREF(by_value);
                    Py_DECREF(entries);
                    return nullptr;
                }
            }
        }
    }

    PyObject* res = PyList_New((Py_ssize_t)groups_out.size());
    if (!res) {
        Py_DECREF(by_value);
        Py_DECREF(entries);
        return nullptr;
    }
    for (size_t i = 0; i < groups_out.size(); ++i) {
        Py_INCREF(groups_out[i]);
        PyList_SET_ITEM(res, (Py_ssize_t)i, groups_out[i]);
    }
    Py_DECREF(by_value);
    Py_DECREF(entries);
    return res;
}

static PyObject* py_unique_lists(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    PyObject* layout = args[0];
    PyObject* table = args[1];

    PyObject* groups = py_grouped_lists(nullptr, layout);
    if (!groups) return nullptr;

    PyObject* named_list = get_dc_attr(table, G.k_named_d_tensors);
    if (!named_list) {
        Py_DECREF(groups);
        return nullptr;
    }
    PyObject* id_to_order = build_index_dict_from_list(named_list);
    Py_DECREF(named_list);
    if (!id_to_order) {
        Py_DECREF(groups);
        return nullptr;
    }

    struct LeaderRec {
        std::string tid_str;
        int64_t rank;
        PyObject* leader;  // borrowed via groups list
        PyObject* lst;     // borrowed via groups list
    };
    std::vector<LeaderRec> records;
    Py_ssize_t ng = PyList_GET_SIZE(groups);
    records.reserve((size_t)ng);

    PyObject* seen_leaders = PyDict_New();
    if (!seen_leaders) {
        Py_DECREF(id_to_order);
        Py_DECREF(groups);
        return nullptr;
    }

    for (Py_ssize_t gi = 0; gi < ng; ++gi) {
        PyObject* pair = PyList_GET_ITEM(groups, gi);
        PyObject* lst = PyTuple_GET_ITEM(pair, 0);
        PyObject* positions = PyTuple_GET_ITEM(pair, 1);
        Py_ssize_t np = PyList_GET_SIZE(positions);

        PyObject* best_pos = nullptr;
        Py_ssize_t best_order = -1;
        int64_t best_rank = 0;
        std::string best_tid_s;

        for (Py_ssize_t pi = 0; pi < np; ++pi) {
            PyObject* p = PyList_GET_ITEM(positions, pi);
            PyObject* tid = get_dc_attr(p, G.k_tensor_id);
            PyObject* rk_obj = get_dc_attr(p, G.k_rank);
            if (!tid || !rk_obj) {
                Py_XDECREF(tid);
                Py_XDECREF(rk_obj);
                Py_DECREF(seen_leaders);
                Py_DECREF(id_to_order);
                Py_DECREF(groups);
                return nullptr;
            }
            PyObject* ord_obj = PyDict_GetItemWithError(id_to_order, tid);
            if (ord_obj == nullptr) {
                if (!PyErr_Occurred()) {
                    raise_fail_not_found("tensor_id", tid,
                        "tensor " + repr_str(tid) + " not in DTensorTable");
                }
                Py_DECREF(tid);
                Py_DECREF(rk_obj);
                Py_DECREF(seen_leaders);
                Py_DECREF(id_to_order);
                Py_DECREF(groups);
                return nullptr;
            }
            Py_ssize_t ord = PyLong_AsSsize_t(ord_obj);
            int64_t rk = 0;
            if (!as_int64(rk_obj, rk)) {
                Py_DECREF(tid);
                Py_DECREF(rk_obj);
                Py_DECREF(seen_leaders);
                Py_DECREF(id_to_order);
                Py_DECREF(groups);
                PyErr_SetString(PyExc_TypeError, "rank must be int");
                return nullptr;
            }
            if (best_pos == nullptr || ord < best_order || (ord == best_order && rk < best_rank)) {
                best_pos = p;
                best_order = ord;
                best_rank = rk;
                best_tid_s = utf8_str(tid);
            }
            Py_DECREF(tid);
            Py_DECREF(rk_obj);
        }

        PyObject* prev = PyDict_GetItemWithError(seen_leaders, best_pos);
        if (prev != nullptr) {
            int eq = (prev == lst) ? 1 : PyObject_RichCompareBool(prev, lst, Py_EQ);
            if (eq != 1) {
                if (eq >= 0) raise_fail_arg("tensor_entries", "different physical lists share a leader");
                Py_DECREF(seen_leaders);
                Py_DECREF(id_to_order);
                Py_DECREF(groups);
                return nullptr;
            }
        } else {
            if (PyErr_Occurred() || PyDict_SetItem(seen_leaders, best_pos, lst) < 0) {
                Py_DECREF(seen_leaders);
                Py_DECREF(id_to_order);
                Py_DECREF(groups);
                return nullptr;
            }
            records.push_back({std::move(best_tid_s), best_rank, best_pos, lst});
        }
    }
    Py_DECREF(seen_leaders);
    Py_DECREF(id_to_order);

    std::sort(records.begin(), records.end(), [](const LeaderRec& a, const LeaderRec& b) {
        if (a.tid_str != b.tid_str) return a.tid_str < b.tid_str;
        return a.rank < b.rank;
    });

    PyObject* out = PyDict_New();
    if (!out) {
        Py_DECREF(groups);
        return nullptr;
    }
    for (const auto& rec : records) {
        if (PyDict_SetItem(out, rec.leader, rec.lst) < 0) {
            Py_DECREF(out);
            Py_DECREF(groups);
            return nullptr;
        }
    }
    Py_DECREF(groups);
    return out;
}

// ---------------------------------------------------------------------------
// 7. CppMetadataSnapshot (Py_TPFLAGS_HAVE_GC flat C++ structural snapshot)
// ---------------------------------------------------------------------------

struct SnapSpan {
    PyObject* obj;
    uint32_t offset;
    uint32_t count;
};
struct SnapProd {
    PyObject* obj;
    PyObject* cls;
    const std::vector<PyObject*>* fields;  // borrowed from G.dc_fields
    uint32_t offset;
    uint32_t count;
};
struct SnapTag {
    PyObject* obj;
    PyObject* cls;
    PyObject* val;
};

struct CppMetadataSnapshotObject {
    PyObject_HEAD
    std::vector<PyObject*>* roots;
    std::vector<SnapSpan>* lists;
    std::vector<SnapSpan>* dicts;
    std::vector<SnapProd>* prods;
    std::vector<SnapTag>* tags;
    std::vector<PyObject*>* arena;
};

static int Snap_traverse(CppMetadataSnapshotObject* self, visitproc visit, void* arg) {
    if (self->roots) {
        for (PyObject* p : *self->roots) { Py_VISIT(p); }
    }
    if (self->lists) {
        for (const auto& x : *self->lists) { Py_VISIT(x.obj); }
    }
    if (self->dicts) {
        for (const auto& x : *self->dicts) { Py_VISIT(x.obj); }
    }
    if (self->prods) {
        for (const auto& x : *self->prods) {
            Py_VISIT(x.obj);
            Py_VISIT(x.cls);
        }
    }
    if (self->tags) {
        for (const auto& x : *self->tags) {
            Py_VISIT(x.obj);
            Py_VISIT(x.cls);
            Py_VISIT(x.val);
        }
    }
    if (self->arena) {
        for (PyObject* p : *self->arena) { Py_VISIT(p); }
    }
    return 0;
}

static void decref_snap_vectors(CppMetadataSnapshotObject* self) {
    if (self->roots) {
        for (PyObject* p : *self->roots) Py_XDECREF(p);
        delete self->roots;
        self->roots = nullptr;
    }
    if (self->lists) {
        for (const auto& x : *self->lists) Py_XDECREF(x.obj);
        delete self->lists;
        self->lists = nullptr;
    }
    if (self->dicts) {
        for (const auto& x : *self->dicts) Py_XDECREF(x.obj);
        delete self->dicts;
        self->dicts = nullptr;
    }
    if (self->prods) {
        for (const auto& x : *self->prods) {
            Py_XDECREF(x.obj);
            Py_XDECREF(x.cls);
        }
        delete self->prods;
        self->prods = nullptr;
    }
    if (self->tags) {
        for (const auto& x : *self->tags) {
            Py_XDECREF(x.obj);
            Py_XDECREF(x.cls);
            Py_XDECREF(x.val);
        }
        delete self->tags;
        self->tags = nullptr;
    }
    if (self->arena) {
        for (PyObject* p : *self->arena) Py_XDECREF(p);
        delete self->arena;
        self->arena = nullptr;
    }
}

static int Snap_clear(CppMetadataSnapshotObject* self) {
    decref_snap_vectors(self);
    return 0;
}

static void Snap_dealloc(CppMetadataSnapshotObject* self) {
    PyObject_GC_UnTrack(self);
    decref_snap_vectors(self);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static inline bool is_scalar_immutable(PyTypeObject* tp) {
    return tp == &PyUnicode_Type || tp == &PyLong_Type || tp == &PyBool_Type ||
           tp == &PyBytes_Type || tp == &PyFloat_Type || tp == Py_TYPE(Py_None);
}

static PyObject* Snap_matches(PyObject* self_obj, PyObject* const* args, Py_ssize_t nargs) {
    CppMetadataSnapshotObject* self = (CppMetadataSnapshotObject*)self_obj;
    if (!self->roots || (Py_ssize_t)self->roots->size() != nargs) Py_RETURN_FALSE;
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        if ((*self->roots)[(size_t)i] != args[i]) Py_RETURN_FALSE;
    }
    const std::vector<PyObject*>& arena = *self->arena;
    for (const auto& l : *self->lists) {
        if (!PyList_CheckExact(l.obj) || (uint32_t)PyList_GET_SIZE(l.obj) != l.count) Py_RETURN_FALSE;
        PyObject** cur = ((PyListObject*)l.obj)->ob_item;
        const PyObject* const* old = arena.data() + l.offset;
        for (uint32_t i = 0; i < l.count; ++i) {
            if (cur[i] != old[i]) Py_RETURN_FALSE;
        }
    }
    for (const auto& d : *self->dicts) {
        if (!PyDict_CheckExact(d.obj) || (uint32_t)(2 * PyDict_GET_SIZE(d.obj)) != d.count) {
            Py_RETURN_FALSE;
        }
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        uint32_t idx = 0;
        const PyObject* const* old = arena.data() + d.offset;
        while (PyDict_Next(d.obj, &pos, &k, &v)) {
            if (old[idx] != k || old[idx + 1] != v) Py_RETURN_FALSE;
            idx += 2;
        }
    }
    for (const auto& pr : *self->prods) {
        if ((PyObject*)Py_TYPE(pr.obj) != pr.cls) Py_RETURN_FALSE;
        const PyObject* const* old = arena.data() + pr.offset;
        const auto& fields = *pr.fields;
        for (uint32_t i = 0; i < pr.count; ++i) {
            PyObject* cur_v = get_dc_attr(pr.obj, fields[i]);
            if (!cur_v) {
                PyErr_Clear();
                Py_RETURN_FALSE;
            }
            bool same = (cur_v == old[i]);
            Py_DECREF(cur_v);
            if (!same) Py_RETURN_FALSE;
        }
    }
    for (const auto& tg : *self->tags) {
        if ((PyObject*)Py_TYPE(tg.obj) != tg.cls) Py_RETURN_FALSE;
        PyObject* cur_v = PyObject_GetAttr(tg.obj, G.k_value);
        if (!cur_v) {
            PyErr_Clear();
            Py_RETURN_FALSE;
        }
        bool same = (cur_v == tg.val);
        Py_DECREF(cur_v);
        if (!same) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

static PyMethodDef Snap_methods[] = {
    {"matches", (PyCFunction)(void*)Snap_matches, METH_FASTCALL, "Check snapshot identity"},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject CppMetadataSnapshotType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "_gdtensor_cpp.MetadataSnapshot",
    sizeof(CppMetadataSnapshotObject),
    0,
    (destructor)Snap_dealloc,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    "Fast C++ MetadataSnapshot",
    (traverseproc)Snap_traverse,
    (inquiry)Snap_clear,
    0, 0, 0, 0,
    Snap_methods,
};

static PyObject* py_capture_snapshot(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    CppMetadataSnapshotObject* snap = PyObject_GC_New(CppMetadataSnapshotObject, &CppMetadataSnapshotType);
    if (!snap) return nullptr;
    snap->roots = new std::vector<PyObject*>();
    snap->lists = new std::vector<SnapSpan>();
    snap->dicts = new std::vector<SnapSpan>();
    snap->prods = new std::vector<SnapProd>();
    snap->tags = new std::vector<SnapTag>();
    snap->arena = new std::vector<PyObject*>();
    PyObject_GC_Track(snap);

    std::unordered_set<PyObject*> seen;
    std::vector<PyObject*> todo;
    snap->roots->reserve((size_t)nargs);
    snap->arena->reserve(65536);
    todo.reserve(4096);
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        Py_INCREF(args[i]);
        snap->roots->push_back(args[i]);
        todo.push_back(args[i]);
    }

    while (!todo.empty()) {
        PyObject* obj = todo.back();
        todo.pop_back();
        if (!seen.insert(obj).second) continue;

        PyTypeObject* tp = Py_TYPE(obj);
        if (is_scalar_immutable(tp)) continue;
        if (tp == &PyTuple_Type) {
            Py_ssize_t n = PyTuple_GET_SIZE(obj);
            for (Py_ssize_t i = 0; i < n; ++i) {
                todo.push_back(PyTuple_GET_ITEM(obj, i));
            }
            continue;
        }
        if (tp == &PyList_Type) {
            Py_ssize_t n = PyList_GET_SIZE(obj);
            uint32_t off = (uint32_t)snap->arena->size();
            PyObject** items = ((PyListObject*)obj)->ob_item;
            for (Py_ssize_t i = 0; i < n; ++i) {
                Py_INCREF(items[i]);
                snap->arena->push_back(items[i]);
                todo.push_back(items[i]);
            }
            Py_INCREF(obj);
            snap->lists->push_back({obj, off, (uint32_t)n});
            continue;
        }
        if (tp == &PyDict_Type) {
            uint32_t off = (uint32_t)snap->arena->size();
            PyObject* k = nullptr;
            PyObject* v = nullptr;
            Py_ssize_t pos = 0;
            uint32_t cnt = 0;
            while (PyDict_Next(obj, &pos, &k, &v)) {
                Py_INCREF(k);
                Py_INCREF(v);
                snap->arena->push_back(k);
                snap->arena->push_back(v);
                todo.push_back(k);
                todo.push_back(v);
                cnt += 2;
            }
            Py_INCREF(obj);
            snap->dicts->push_back({obj, off, cnt});
            continue;
        }
        if (G.tag_types.count((PyObject*)tp)) {
            PyObject* val = PyObject_GetAttr(obj, G.k_value);
            if (!val) {
                PyErr_Clear();
                Py_DECREF(snap);
                Py_RETURN_NONE;
            }
            Py_INCREF(obj);
            Py_INCREF((PyObject*)tp);
            snap->tags->push_back({obj, (PyObject*)tp, val});
            todo.push_back(val);
            continue;
        }
        auto it = G.dc_fields.find((PyObject*)tp);
        if (it != G.dc_fields.end()) {
            const auto& fields = it->second;
            uint32_t off = (uint32_t)snap->arena->size();
            uint32_t n = (uint32_t)fields.size();
            for (PyObject* fname : fields) {
                PyObject* val = get_dc_attr(obj, fname);
                if (!val) {
                    PyErr_Clear();
                    Py_DECREF(snap);
                    Py_RETURN_NONE;
                }
                snap->arena->push_back(val);  // steals ref
                todo.push_back(val);
            }
            Py_INCREF(obj);
            Py_INCREF((PyObject*)tp);
            snap->prods->push_back({obj, (PyObject*)tp, &fields, off, n});
            continue;
        }
        Py_DECREF(snap);
        Py_RETURN_NONE;
    }
    return (PyObject*)snap;
}

// ---------------------------------------------------------------------------
// 8. C++ Recursive check_constraints
// ---------------------------------------------------------------------------

static PyObject* cpp_check_node(PyObject* val, std::unordered_set<PyObject*>& seen);

static PyObject* cpp_check_extra(PyObject* obj) {
    PyObject* cls = (PyObject*)Py_TYPE(obj);

    if (cls == G.GlobalTensorMeta) {
        PyObject* gshape = get_dc_attr(obj, G.k_global_shape);
        PyObject* itemsize = get_dc_attr(obj, G.k_itemsize);
        PyObject* dtype = get_dc_attr(obj, G.k_dtype);
        if (!gshape || !itemsize || !dtype) {
            Py_XDECREF(gshape);
            Py_XDECREF(itemsize);
            Py_XDECREF(dtype);
            return nullptr;
        }
        if (PyObject_Not(gshape) == 1) {
            Py_DECREF(gshape);
            Py_DECREF(itemsize);
            Py_DECREF(dtype);
            return make_constraint_err(obj, "global_shape_non_empty", "global_shape is empty");
        }
        Py_DECREF(gshape);
        int64_t isz = 0;
        bool bad_isz = false;
        if (as_int64(itemsize, isz)) {
            bad_isz = (isz <= 0);
        } else {
            PyObject* zero = PyLong_FromLong(0);
            if (!zero) {
                Py_DECREF(itemsize); Py_DECREF(dtype);
                return nullptr;
            }
            int le = PyObject_RichCompareBool(itemsize, zero, Py_LE);
            Py_DECREF(zero);
            if (le < 0) {
                Py_DECREF(itemsize); Py_DECREF(dtype);
                return nullptr;
            }
            bad_isz = (le == 1);
        }
        if (bad_isz) {
            std::string msg = "itemsize=" + repr_str(itemsize);
            Py_DECREF(itemsize);
            Py_DECREF(dtype);
            return make_constraint_err(obj, "itemsize_positive", msg);
        }
        Py_DECREF(itemsize);
        if (PyObject_Not(dtype) == 1) {
            Py_DECREF(dtype);
            return make_constraint_err(obj, "dtype_non_empty", "dtype is empty");
        }
        Py_DECREF(dtype);
        Py_RETURN_NONE;
    }

    if (cls == G.NamedDTensor) {
        PyObject* tid = get_dc_attr(obj, G.k_global_tensor_id);
        if (!tid) return nullptr;
        bool empty = (PyObject_Not(tid) == 1);
        Py_DECREF(tid);
        if (empty) {
            return make_constraint_err(obj, "global_tensor_id_non_empty", "global_tensor_id is empty");
        }
        Py_RETURN_NONE;
    }

    if (cls == G.DTensorTable) {
        PyObject* nds = get_dc_attr(obj, G.k_named_d_tensors);
        if (!nds) return nullptr;
        PyObject* fast = PySequence_Fast(nds, "named_d_tensors");
        Py_DECREF(nds);
        if (!fast) return nullptr;
        Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
        std::unordered_set<std::string> seen_ids;
        std::unordered_set<PyObject*> seen_ptrs;
        seen_ids.reserve((size_t)n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* nd = PySequence_Fast_GET_ITEM(fast, i);
            PyObject* tid = get_dc_attr(nd, G.k_global_tensor_id);
            if (!tid) {
                Py_DECREF(fast);
                return nullptr;
            }
            if (PyUnicode_Check(tid)) {
                if (!seen_ptrs.insert(tid).second || !seen_ids.insert(utf8_str(tid)).second) {
                    std::string msg = "duplicate tensor id " + utf8_str(tid);
                    Py_DECREF(tid);
                    Py_DECREF(fast);
                    return make_constraint_err(obj, "global_tensor_id_unique", msg);
                }
            } else {
                std::string s = repr_str(tid);
                if (!seen_ids.insert(s).second) {
                    Py_DECREF(tid);
                    Py_DECREF(fast);
                    return make_constraint_err(obj, "global_tensor_id_unique", "duplicate tensor id " + s);
                }
            }
            Py_DECREF(tid);
        }
        Py_DECREF(fast);
        Py_RETURN_NONE;
    }

    if (cls == G.ArrangedMesh) {
        PyObject* sz = get_dc_attr(obj, G.k_size);
        if (!sz) return nullptr;
        int64_t val_i = 0;
        bool valid = PyObject_TypeCheck(sz, (PyTypeObject*)G.Box);
        if (valid) {
            PyObject* v = PyObject_GetAttr(sz, G.k_value);
            if (!v) {
                Py_DECREF(sz);
                return nullptr;
            }
            // Note: bool is subclass of int -> check_constraints allows > 0 unless bool? constraints.py says isinstance(o.size.value, int) and <= 0
            valid = PyLong_Check(v) && as_int64(v, val_i) && val_i > 0;
            if (!valid && PyLong_Check(v) && !PyErr_Occurred()) {
                // Might be bigint > INT64_MAX > 0
                PyObject* zero = PyLong_FromLong(0);
                valid = PyObject_RichCompareBool(v, zero, Py_GT) == 1;
                Py_DECREF(zero);
            }
            Py_DECREF(v);
        }
        if (!valid) {
            std::string msg = "size=" + repr_str(sz);
            Py_DECREF(sz);
            return make_constraint_err(obj, "size_positive", msg);
        }
        Py_DECREF(sz);
        Py_RETURN_NONE;
    }

    if (cls == G.LiteralMesh) {
        PyObject* ranks = get_dc_attr(obj, G.k_ranks);
        PyObject* mx = get_dc_attr(obj, G.k_max);
        if (!ranks || !mx) {
            Py_XDECREF(ranks);
            Py_XDECREF(mx);
            return nullptr;
        }
        if (PyObject_Not(ranks) == 1) {
            Py_DECREF(ranks);
            Py_DECREF(mx);
            return make_constraint_err(obj, "ranks_non_empty", "ranks is empty");
        }
        int64_t max_v = 0;
        bool ok_mx = PyObject_TypeCheck(mx, (PyTypeObject*)G.Box);
        if (ok_mx) {
            PyObject* v = PyObject_GetAttr(mx, G.k_value);
            if (!v) {
                Py_DECREF(ranks);
                Py_DECREF(mx);
                return nullptr;
            }
            ok_mx = PyLong_Check(v) && as_int64(v, max_v);
            Py_DECREF(v);
        }
        if (!ok_mx) {
            std::string msg = "max=" + repr_str(mx);
            Py_DECREF(ranks);
            Py_DECREF(mx);
            return make_constraint_err(obj, "max_tagged_int", msg);
        }
        Py_DECREF(mx);

        PyObject* fast = PySequence_Fast(ranks, "ranks");
        Py_DECREF(ranks);
        if (!fast) return nullptr;
        Py_ssize_t rn = PySequence_Fast_GET_SIZE(fast);
        std::unordered_set<int64_t> seen_r;
        seen_r.reserve((size_t)rn);
        for (Py_ssize_t i = 0; i < rn; ++i) {
            int64_t r = 0;
            if (!as_int64(PySequence_Fast_GET_ITEM(fast, i), r) || r < 0 || r >= max_v) {
                Py_DECREF(fast);
                return make_constraint_err(obj, "ranks_in_range",
                                           "rank outside [0, " + std::to_string(max_v) + ")");
            }
            seen_r.insert(r);
        }
        bool dup = seen_r.size() != (size_t)rn;
        Py_DECREF(fast);
        if (dup) {
            return make_constraint_err(obj, "ranks_unique", "ranks contain duplicates");
        }
        Py_RETURN_NONE;
    }

    if (cls == G.NaiveDTensor) {
        // Fast check for non-cache Compute/Storage mesh! Delegate cache meshes & weird cases cleanly
        PyObject* mesh = get_dc_attr(obj, G.k_mesh);
        if (!mesh) return nullptr;
        // Walk PermutedMesh to see if StCacheOuterProductMesh -> delegate to Python hook
        PyObject* base = mesh;
        Py_INCREF(base);
        while (is_exact(base, G.PermutedMesh)) {
            PyObject* u = get_dc_attr(base, G.k_underlying_mesh);
            Py_DECREF(base);
            if (!u) {
                Py_DECREF(mesh);
                return nullptr;
            }
            base = u;
        }
        bool is_cache_b = (Py_TYPE(base) && std::strcmp(Py_TYPE(base)->tp_name, "StCacheOuterProductMesh") == 0);
        Py_DECREF(base);
        if (is_cache_b) {
            Py_DECREF(mesh);
            auto hook_it = G.py_extra_hooks.find(cls);
            if (hook_it != G.py_extra_hooks.end()) {
                return PyObject_CallFunctionObjArgs(hook_it->second, obj, nullptr);
            }
            Py_RETURN_NONE;
        }

        // Get mesh shape in C++
        std::vector<int64_t> mshape;
        int64_t fw = 0;
        FastMeshKind fkind = recognize_fast_arranged_mesh(mesh, fw, mshape);
        if (fkind == FastMeshKind::NONE) {
            // Try Storage or Compute resolution to get shape (catching Fail)
            PyObject* root = mesh;
            Py_INCREF(root);
            while (is_exact(root, G.ReshapedMesh) || is_exact(root, G.PermutedMesh) || is_exact(root, G.SlicedMesh)) {
                PyObject* u = get_dc_attr(root, G.k_underlying_mesh);
                Py_DECREF(root);
                if (!u) {
                    Py_DECREF(mesh);
                    return nullptr;
                }
                root = u;
            }
            bool is_storage_root = is_exact(root, G.SlotOuterProductMesh);
            Py_DECREF(root);
            if (is_storage_root) {
                StorageMeshPlan sp;
                if (!build_storage_mesh_plan(mesh, sp)) {
                    Py_DECREF(mesh);
                    if (PyErr_ExceptionMatches(G.FailCls)) {
                        PyObject *exc_t, *exc_v, *exc_tb;
                        PyErr_Fetch(&exc_t, &exc_v, &exc_tb);
                        PyErr_NormalizeException(&exc_t, &exc_v, &exc_tb);
                        PyObject* err_o = PyObject_GetAttrString(exc_v, "error");
                        PyObject* msg_o = err_o ? PyObject_GetAttr(err_o, G.k_msg) : nullptr;
                        std::string m = msg_o ? utf8_str(msg_o) : "";
                        Py_XDECREF(msg_o);
                        Py_XDECREF(err_o);
                        Py_XDECREF(exc_t); Py_XDECREF(exc_v); Py_XDECREF(exc_tb);
                        return make_constraint_err(obj, "mesh_valid", m);
                    }
                    // Other python exception -> turn into mesh_valid string
                    PyObject *exc_t, *exc_v, *exc_tb;
                    PyErr_Fetch(&exc_t, &exc_v, &exc_tb);
                    PyErr_NormalizeException(&exc_t, &exc_v, &exc_tb);
                    std::string m = exc_v ? repr_str(exc_v) : "invalid mesh";
                    Py_XDECREF(exc_t); Py_XDECREF(exc_v); Py_XDECREF(exc_tb);
                    return make_constraint_err(obj, "mesh_valid", m);
                }
                if (sp.needs_py_fallback) {
                    Py_DECREF(mesh);
                    auto hook_it = G.py_extra_hooks.find(cls);
                    return hook_it != G.py_extra_hooks.end()
                        ? PyObject_CallFunctionObjArgs(hook_it->second, obj, nullptr)
                        : Py_NewRef(Py_None);
                }
                mshape = std::move(sp.shape);
            } else {
                ResolvedParticipantMesh rm;
                if (!eval_compute_mesh(mesh, rm)) {
                    Py_DECREF(mesh);
                    PyObject *exc_t, *exc_v, *exc_tb;
                    PyErr_Fetch(&exc_t, &exc_v, &exc_tb);
                    PyErr_NormalizeException(&exc_t, &exc_v, &exc_tb);
                    PyObject* err_o = PyErr_ExceptionMatches(G.FailCls) || (exc_v && PyObject_HasAttrString(exc_v, "error"))
                        ? PyObject_GetAttrString(exc_v, "error") : nullptr;
                    PyObject* msg_o = err_o ? PyObject_GetAttr(err_o, G.k_msg) : nullptr;
                    std::string m;
                    if (msg_o) {
                        m = utf8_str(msg_o);
                    } else if (exc_v) {
                        PyObject* s_o = PyObject_Str(exc_v);
                        m = s_o ? utf8_str(s_o) : "invalid mesh";
                        Py_XDECREF(s_o);
                    } else {
                        m = "invalid mesh";
                    }
                    Py_XDECREF(msg_o); Py_XDECREF(err_o);
                    Py_XDECREF(exc_t); Py_XDECREF(exc_v); Py_XDECREF(exc_tb);
                    return make_constraint_err(obj, "mesh_valid", m);
                }
                if (rm.needs_py_fallback) {
                    Py_DECREF(mesh);
                    auto hook_it = G.py_extra_hooks.find(cls);
                    return hook_it != G.py_extra_hooks.end()
                        ? PyObject_CallFunctionObjArgs(hook_it->second, obj, nullptr)
                        : Py_NewRef(Py_None);
                }
                mshape = std::move(rm.shape);
            }
        }
        Py_DECREF(mesh);

        PyObject* pls = get_dc_attr(obj, G.k_placements);
        PyObject* meta = get_dc_attr(obj, G.k_global_tensor_meta);
        if (!pls || !meta) {
            Py_XDECREF(pls);
            Py_XDECREF(meta);
            return nullptr;
        }
        PyObject* gshape = get_dc_attr(meta, G.k_global_shape);
        Py_DECREF(meta);
        PyObject* fast_p = PySequence_Fast(pls, "placements");
        PyObject* fast_s = gshape ? PySequence_Fast(gshape, "global_shape") : nullptr;
        Py_DECREF(pls);
        Py_XDECREF(gshape);
        if (!fast_p || !fast_s) {
            Py_XDECREF(fast_p);
            Py_XDECREF(fast_s);
            return nullptr;
        }
        Py_ssize_t np_len = PySequence_Fast_GET_SIZE(fast_p);
        Py_ssize_t nd = PySequence_Fast_GET_SIZE(fast_s);
        Py_DECREF(fast_s);
        if ((size_t)np_len != mshape.size()) {
            Py_DECREF(fast_p);
            return make_constraint_err(obj, "placements_match_mesh",
                std::to_string(np_len) + " placements for mesh ndim " + std::to_string(mshape.size()));
        }
        for (Py_ssize_t i = 0; i < np_len; ++i) {
            PyObject* p = PySequence_Fast_GET_ITEM(fast_p, i);
            if (is_exact(p, G.Shard)) {
                PyObject* ax_o = get_dc_attr(p, G.k_axis);
                int64_t ax = 0;
                bool ok_ax = ax_o && as_int64(ax_o, ax);
                Py_XDECREF(ax_o);
                if (!ok_ax || ax < 0 || ax >= nd) {
                    Py_DECREF(fast_p);
                    return make_constraint_err(obj, "placements_match_meta",
                        "Shard axis " + std::to_string(ax) + " out of range for ndim " + std::to_string(nd));
                }
            }
        }
        Py_DECREF(fast_p);
        Py_RETURN_NONE;
    }

    if (cls == G.ComputeDTensorsView || cls == G.StorageDTensorsView) {
        PyObject* table = get_dc_attr(obj, G.k_d_tensor_table);
        PyObject* view_ids = get_dc_attr(obj, G.k_tensor_ids);
        PyObject* acc = get_dc_attr(obj, G.k_data_accessor);
        if (!table || !view_ids || !acc) {
            Py_XDECREF(table); Py_XDECREF(view_ids); Py_XDECREF(acc);
            return nullptr;
        }
        PyObject* nds = get_dc_attr(table, G.k_named_d_tensors);
        Py_DECREF(table);
        if (!nds) {
            Py_DECREF(view_ids); Py_DECREF(acc);
            return nullptr;
        }
        PyObject* fast_nds = PySequence_Fast(nds, "named_d_tensors");
        PyObject* fast_vids = PySequence_Fast(view_ids, "tensor_ids");
        Py_DECREF(nds);
        Py_DECREF(view_ids);
        if (!fast_nds || !fast_vids) {
            Py_XDECREF(fast_nds); Py_XDECREF(fast_vids); Py_DECREF(acc);
            return nullptr;
        }
        Py_ssize_t n_t = PySequence_Fast_GET_SIZE(fast_nds);
        Py_ssize_t n_v = PySequence_Fast_GET_SIZE(fast_vids);
        bool ids_equal = (n_t == n_v);
        std::vector<PyObject*> table_id_objs((size_t)n_t);
        std::unordered_set<std::string> id_set;
        std::unordered_set<PyObject*> id_ptrs;
        id_set.reserve((size_t)n_t);
        for (Py_ssize_t i = 0; i < n_t; ++i) {
            PyObject* nd = PySequence_Fast_GET_ITEM(fast_nds, i);
            PyObject* tid = get_dc_attr(nd, G.k_global_tensor_id);
            if (!tid) {
                for (Py_ssize_t j = 0; j < i; ++j) Py_DECREF(table_id_objs[(size_t)j]);
                Py_DECREF(fast_nds); Py_DECREF(fast_vids); Py_DECREF(acc);
                return nullptr;
            }
            table_id_objs[(size_t)i] = tid;
            if (ids_equal) {
                PyObject* vid = PySequence_Fast_GET_ITEM(fast_vids, i);
                if (vid != tid) {
                    int eq = PyObject_RichCompareBool(vid, tid, Py_EQ);
                    if (eq != 1) ids_equal = false;
                }
            }
        }
        Py_DECREF(fast_nds);
        if (!ids_equal) {
            for (PyObject* p : table_id_objs) Py_DECREF(p);
            Py_DECREF(fast_vids); Py_DECREF(acc);
            return make_constraint_err(obj, "tensor_ids_match_table",
                                       "tensor_ids order differs from d_tensor_table");
        }
        if (cls == G.ComputeDTensorsView) {
            for (PyObject* p : table_id_objs) Py_DECREF(p);
            Py_DECREF(fast_vids);
            bool acc_none = (acc == Py_None);
            Py_DECREF(acc);
            if (acc_none) {
                return make_constraint_err(obj, "data_accessor_non_nil", "data_accessor is nil");
            }
            Py_RETURN_NONE;
        }
        // StorageDTensorsView extra checks (deduplicated pointer checks!!)
        for (Py_ssize_t i = 0; i < n_v; ++i) {
            PyObject* vid = PySequence_Fast_GET_ITEM(fast_vids, i);
            if (PyUnicode_Check(vid)) {
                if (id_ptrs.insert(vid).second) id_set.insert(utf8_str(vid));
            } else {
                id_set.insert(repr_str(vid));
            }
        }
        Py_DECREF(fast_vids);

        PyObject* layout = get_dc_attr(obj, G.k_physical_layout);
        if (!layout) {
            for (PyObject* p : table_id_objs) Py_DECREF(p);
            Py_DECREF(acc);
            return nullptr;
        }
        PyObject* entries = (layout == Py_None) ? PyDict_New() : get_dc_attr(layout, G.k_tensor_entries);
        Py_DECREF(layout);
        if (!entries) {
            for (PyObject* p : table_id_objs) Py_DECREF(p);
            Py_DECREF(acc);
            return nullptr;
        }
        // Pass 1: check all pos.tensor_id in ids AND deduplicate lst pointers!
        std::vector<PyObject*> unique_lsts;
        std::unordered_set<PyObject*> seen_lsts;
        PyObject *pos = nullptr, *lst = nullptr;
        Py_ssize_t dpos = 0;
        while (PyDict_Next(entries, &dpos, &pos, &lst)) {
            PyObject* ptid = get_dc_attr(pos, G.k_tensor_id);
            if (!ptid) {
                Py_DECREF(entries); Py_DECREF(acc);
                for (PyObject* p : table_id_objs) Py_DECREF(p);
                return nullptr;
            }
            bool in_table = false;
            if (PyUnicode_Check(ptid)) {
                in_table = (id_ptrs.count(ptid) > 0) || (id_set.count(utf8_str(ptid)) > 0);
            } else {
                in_table = (id_set.count(repr_str(ptid)) > 0);
            }
            if (!in_table) {
                std::string m = "layout tensor " + utf8_str(ptid) + " not in d_tensor_table";
                Py_DECREF(ptid); Py_DECREF(entries); Py_DECREF(acc);
                for (PyObject* p : table_id_objs) Py_DECREF(p);
                return make_constraint_err(obj, "layout_tensor_in_table", m);
            }
            Py_DECREF(ptid);
            if (seen_lsts.insert(lst).second) unique_lsts.push_back(lst);
        }
        // Pass 2: check lst.tensor_ids == table_ids ONLY ONCE PER UNIQUE POINTER (or unique lst.tensor_ids ptr!)
        std::unordered_set<PyObject*> checked_lbl_ptrs;
        for (PyObject* u_lst : unique_lsts) {
            PyObject* l_ids = get_dc_attr(u_lst, G.k_tensor_ids);
            if (!l_ids) {
                Py_DECREF(entries); Py_DECREF(acc);
                for (PyObject* p : table_id_objs) Py_DECREF(p);
                return nullptr;
            }
            if (checked_lbl_ptrs.insert(l_ids).second) {
                PyObject* fast_l = PySequence_Fast(l_ids, "tensor_ids");
                Py_DECREF(l_ids);
                if (!fast_l) {
                    Py_DECREF(entries); Py_DECREF(acc);
                    for (PyObject* p : table_id_objs) Py_DECREF(p);
                    return nullptr;
                }
                bool match = (PySequence_Fast_GET_SIZE(fast_l) == n_t);
                if (match) {
                    for (Py_ssize_t i = 0; i < n_t; ++i) {
                        PyObject* x = PySequence_Fast_GET_ITEM(fast_l, i);
                        if (x != table_id_objs[(size_t)i]) {
                            if (PyObject_RichCompareBool(x, table_id_objs[(size_t)i], Py_EQ) != 1) {
                                match = false;
                                break;
                            }
                        }
                    }
                }
                Py_DECREF(fast_l);
                if (!match) {
                    Py_DECREF(entries); Py_DECREF(acc);
                    for (PyObject* p : table_id_objs) Py_DECREF(p);
                    return make_constraint_err(obj, "list_labels_match_table",
                                               "list labels must equal DTensorTable header order");
                }
            } else {
                Py_DECREF(l_ids);
            }
        }
        Py_DECREF(entries);
        for (PyObject* p : table_id_objs) Py_DECREF(p);

        PyObject* bs = get_dc_attr(obj, G.k_begin_save);
        PyObject* bl = get_dc_attr(obj, G.k_begin_load);
        bool nil_cb = (acc == Py_None) || (bs == Py_None) || (bl == Py_None);
        Py_DECREF(acc);
        Py_XDECREF(bs);
        Py_XDECREF(bl);
        if (nil_cb) {
            return make_constraint_err(obj, "callbacks_non_nil",
                                       "data_accessor / begin_save / begin_load must be set");
        }
        Py_RETURN_NONE;
    }

    if (cls == G.PhysicalLayoutTable || cls == G.DisjointStorageMeshList) {
        // Fallback cleanly to Python hook if complex or error-priority sensitive?
        // Actually optimize BOTH fast path directly in C++ when valid/rectangles, fallback only on errors or Reshaped!
        auto hook_it = G.py_extra_hooks.find(cls);
        if (cls == G.DisjointStorageMeshList) {
            PyObject* ms = get_dc_attr(obj, G.k_disjoint_storage_mesh_list);
            PyObject* ids = get_dc_attr(obj, G.k_tensor_ids);
            if (!ms || !ids) {
                Py_XDECREF(ms); Py_XDECREF(ids);
                return nullptr;
            }
            if (PyObject_Not(ms) == 1) {
                Py_DECREF(ms); Py_DECREF(ids);
                return make_constraint_err(obj, "list_non_empty", "disjoint_storage_mesh_list is empty");
            }
            Py_DECREF(ms); Py_DECREF(ids);
            std::vector<CellTW> cells;
            bool fb = false;
            if (!eval_disjoint_list_cells(obj, cells, fb, true)) {
                // Delegate exact error diagnostics/priority to Python hook
                PyErr_Clear();
                if (hook_it != G.py_extra_hooks.end()) {
                    return PyObject_CallFunctionObjArgs(hook_it->second, obj, nullptr);
                }
                return nullptr;
            }
            if (fb && hook_it != G.py_extra_hooks.end()) {
                return PyObject_CallFunctionObjArgs(hook_it->second, obj, nullptr);
            }
            Py_RETURN_NONE;
        }
        if (cls == G.PhysicalLayoutTable) {
            // Fast path: check container_format, then grouped_lists cells in C++ bitmap, then _check_file_path_keys!
            PyObject* cf = get_dc_attr(obj, G.k_container_format);
            if (!cf) return nullptr;
            bool fmt_ok = PyUnicode_Check(cf) &&
                (PyUnicode_CompareWithASCIIString(cf, "safetensors") == 0 ||
                 PyUnicode_CompareWithASCIIString(cf, "distcp") == 0);
            if (!fmt_ok) {
                std::string m = "unknown container_format " + repr_str(cf);
                Py_DECREF(cf);
                return make_constraint_err(obj, "container_format_unique", m);
            }
            Py_DECREF(cf);

            PyObject* groups = py_grouped_lists(nullptr, obj);
            if (!groups) {
                // Delegate exact Fail conversion to Python hook
                PyErr_Clear();
                if (hook_it != G.py_extra_hooks.end()) {
                    return PyObject_CallFunctionObjArgs(hook_it->second, obj, nullptr);
                }
                return nullptr;
            }
            std::unordered_set<uint64_t> global_seen;  // (uint64_t(t)<<32) | uint32_t(w) when fits
            bool big_coords = false;
            std::unordered_set<std::string> global_seen_fallback;
            struct LeaderInfo {
                PyObject* lst;
                PyObject* positions;
                CellTW min_cell;
                bool has_cell;
            };
            Py_ssize_t ng = PyList_GET_SIZE(groups);
            std::vector<LeaderInfo> leaders;
            leaders.reserve((size_t)ng);
            std::vector<CellTW> lcells;
            for (Py_ssize_t gi = 0; gi < ng; ++gi) {
                PyObject* pair = PyList_GET_ITEM(groups, gi);
                PyObject* lst = PyTuple_GET_ITEM(pair, 0);
                PyObject* positions = PyTuple_GET_ITEM(pair, 1);
                bool fb = false;
                if (!eval_disjoint_list_cells(lst, lcells, fb, true)) {
                    PyErr_Clear();
                    Py_DECREF(groups);
                    if (hook_it != G.py_extra_hooks.end()) {
                        return PyObject_CallFunctionObjArgs(hook_it->second, obj, nullptr);
                    }
                    return nullptr;
                }
                if (fb) {
                    Py_DECREF(groups);
                    if (hook_it != G.py_extra_hooks.end()) {
                        return PyObject_CallFunctionObjArgs(hook_it->second, obj, nullptr);
                    }
                    Py_RETURN_NONE;
                }
                for (const auto& c : lcells) {
                    if (!big_coords && c.t >= 0 && c.w >= 0 && c.t <= 0xFFFFFFFFLL && c.w <= 0xFFFFFFFFLL) {
                        uint64_t k = ((uint64_t)c.t << 32) | (uint64_t)c.w;
                        if (!global_seen.insert(k).second) {
                            Py_DECREF(groups);
                            return make_constraint_err(obj, "meshes_disjoint", "a slot is covered by two files");
                        }
                    } else {
                        if (!big_coords) {
                            big_coords = true;
                            for (uint64_t ok_k : global_seen) {
                                int64_t ot = (int64_t)(ok_k >> 32);
                                int64_t ow = (int64_t)(ok_k & 0xFFFFFFFFULL);
                                global_seen_fallback.insert(std::to_string(ot) + "," + std::to_string(ow));
                            }
                            global_seen.clear();
                        }
                        std::string sk = std::to_string(c.t) + "," + std::to_string(c.w);
                        if (!global_seen_fallback.insert(std::move(sk)).second) {
                            Py_DECREF(groups);
                            return make_constraint_err(obj, "meshes_disjoint", "a slot is covered by two files");
                        }
                    }
                }
                CellTW mc = lcells.empty() ? CellTW{0, 0} : lcells[0];
                leaders.push_back({lst, positions, mc, !lcells.empty()});
            }

            // Now _check_file_path_keys directly in C++!
            PyObject* entries = get_dc_attr(obj, G.k_tensor_entries);
            PyObject* fpaths = get_dc_attr(obj, G.k_file_paths);
            if (!entries || !fpaths) {
                Py_XDECREF(entries); Py_XDECREF(fpaths);
                Py_DECREF(groups);
                return nullptr;
            }
            PyObject *fp_pos = nullptr, *fp_val = nullptr;
            Py_ssize_t fpos_idx = 0;
            while (PyDict_Next(fpaths, &fpos_idx, &fp_pos, &fp_val)) {
                int in_ent = PyDict_Contains(entries, fp_pos);
                if (in_ent <= 0) {
                    PyObject* tid_o = get_dc_attr(fp_pos, G.k_tensor_id);
                    PyObject* rk_o = get_dc_attr(fp_pos, G.k_rank);
                    std::string m = "file_paths key " + (tid_o ? utf8_str(tid_o) : "?") + "," +
                                    (rk_o ? repr_str(rk_o) : "?") + " is not a tensor entry";
                    Py_XDECREF(tid_o); Py_XDECREF(rk_o);
                    Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    if (in_ent < 0) return nullptr;
                    return make_constraint_err(obj, "file_paths_keys_are_leaders", m);
                }
            }
            for (const auto& li : leaders) {
                if (!li.has_cell) {
                    Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    return make_constraint_err(obj, "list_labels_match_geometry",
                                               "empty DisjointStorageMeshList has no leader");
                }
                PyObject* l_ids = get_dc_attr(li.lst, G.k_tensor_ids);
                PyObject* fast_lids = l_ids ? PySequence_Fast(l_ids, "tensor_ids") : nullptr;
                Py_XDECREF(l_ids);
                if (!fast_lids) {
                    Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    return nullptr;
                }
                if (li.min_cell.t < 0 || li.min_cell.t >= PySequence_Fast_GET_SIZE(fast_lids)) {
                    Py_ssize_t sz = PySequence_Fast_GET_SIZE(fast_lids);
                    Py_DECREF(fast_lids);
                    Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    return make_constraint_err(obj, "list_labels_match_geometry",
                        "row " + std::to_string(li.min_cell.t) + " has no tensor_ids label (got " + std::to_string(sz) + ")");
                }
                PyObject* l_tid = PySequence_Fast_GET_ITEM(fast_lids, (Py_ssize_t)li.min_cell.t);
                PyObject* l_rk = PyLong_FromLongLong(li.min_cell.w);
                PyObject* true_leader = PyObject_CallFunctionObjArgs(G.TensorComponentPos, l_tid, l_rk, nullptr);
                Py_DECREF(l_rk);
                Py_DECREF(fast_lids);
                if (!true_leader) {
                    Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    return nullptr;
                }

                // Count keys in li.positions present in fpaths
                std::vector<PyObject*> keys;
                Py_ssize_t np = PyList_GET_SIZE(li.positions);
                for (Py_ssize_t pi = 0; pi < np; ++pi) {
                    PyObject* p = PyList_GET_ITEM(li.positions, pi);
                    int c = PyDict_Contains(fpaths, p);
                    if (c < 0) {
                        Py_DECREF(true_leader); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                        return nullptr;
                    }
                    if (c > 0) keys.push_back(p);
                }
                if (keys.empty()) {
                    Py_DECREF(true_leader); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    return make_constraint_err(obj, "list_has_file_path", "a physical list has no file path");
                }
                if (keys.size() > 1) {
                    Py_DECREF(true_leader); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    return make_constraint_err(obj, "file_paths_keys_are_leaders",
                                               "a physical list has more than one file path key");
                }
                PyObject* ent = PyDict_GetItemWithError(entries, true_leader);
                bool ent_eq = (ent != nullptr) &&
                    ((ent == li.lst) || (PyObject_RichCompareBool(ent, li.lst, Py_EQ) == 1));
                if (PyErr_Occurred()) {
                    Py_DECREF(true_leader); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    return nullptr;
                }
                if (!ent_eq) {
                    PyObject* ltid = get_dc_attr(true_leader, G.k_tensor_id);
                    PyObject* lrk = get_dc_attr(true_leader, G.k_rank);
                    std::string m = "true leader cell " + (ltid ? utf8_str(ltid) : "?") + "," +
                        (lrk ? repr_str(lrk) : "?") + " has no tensor entry for this physical list";
                    Py_XDECREF(ltid); Py_XDECREF(lrk);
                    Py_DECREF(true_leader); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    return make_constraint_err(obj, "file_paths_keys_are_leaders", m);
                }
                int key_eq = (keys[0] == true_leader) ? 1
                    : PyObject_RichCompareBool(keys[0], true_leader, Py_EQ);
                if (key_eq != 1) {
                    PyObject* ktid = get_dc_attr(keys[0], G.k_tensor_id);
                    PyObject* krk = get_dc_attr(keys[0], G.k_rank);
                    PyObject* ltid = get_dc_attr(true_leader, G.k_tensor_id);
                    PyObject* lrk = get_dc_attr(true_leader, G.k_rank);
                    std::string m = "file_paths key " + (ktid ? utf8_str(ktid) : "?") + "," +
                        (krk ? repr_str(krk) : "?") + " is not the geometric leader " +
                        (ltid ? utf8_str(ltid) : "?") + "," + (lrk ? repr_str(lrk) : "?");
                    Py_XDECREF(ktid); Py_XDECREF(krk); Py_XDECREF(ltid); Py_XDECREF(lrk);
                    Py_DECREF(true_leader); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(groups);
                    if (key_eq < 0) return nullptr;
                    return make_constraint_err(obj, "file_paths_keys_are_leaders", m);
                }
                Py_DECREF(true_leader);
            }
            Py_DECREF(entries);
            Py_DECREF(fpaths);
            Py_DECREF(groups);
            Py_RETURN_NONE;
        }
    }

    if (G.error_types.count(cls)) {
        PyObject* m = get_dc_attr(obj, G.k_msg);
        if (!m) return nullptr;
        bool empty = (PyObject_Not(m) == 1);
        Py_DECREF(m);
        if (empty) return make_constraint_err(obj, "msg_non_empty", "msg is empty");
        Py_RETURN_NONE;
    }

    auto hook_it = G.py_extra_hooks.find(cls);
    if (hook_it != G.py_extra_hooks.end()) {
        return PyObject_CallFunctionObjArgs(hook_it->second, obj, nullptr);
    }
    Py_RETURN_NONE;
}

static PyObject* cpp_check_node(PyObject* val, std::unordered_set<PyObject*>& seen) {
    if (val == Py_None) {
        Py_INCREF(G.ok_none);
        return G.ok_none;
    }
    PyTypeObject* tp = Py_TYPE(val);
    if (tp == &PyLong_Type || tp == &PyFloat_Type || tp == &PyUnicode_Type ||
        tp == &PyBytes_Type || tp == &PyBool_Type) {
        Py_INCREF(G.ok_none);
        return G.ok_none;
    }
    if (PyList_Check(val) || PyTuple_Check(val)) {
        Py_ssize_t n = PyList_Check(val) ? PyList_GET_SIZE(val) : PyTuple_GET_SIZE(val);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PyList_Check(val) ? PyList_GET_ITEM(val, i) : PyTuple_GET_ITEM(val, i);
            PyObject* r = cpp_check_node(item, seen);
            if (!r) return nullptr;
            if ((PyObject*)Py_TYPE(r) == G.Err) return r;
            Py_DECREF(r);
        }
        Py_INCREF(G.ok_none);
        return G.ok_none;
    }
    if (PyDict_Check(val)) {
        PyObject *k = nullptr, *v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(val, &pos, &k, &v)) {
            PyObject* r = cpp_check_node(v, seen);
            if (!r) return nullptr;
            if ((PyObject*)Py_TYPE(r) == G.Err) return r;
            Py_DECREF(r);
        }
        Py_INCREF(G.ok_none);
        return G.ok_none;
    }
    if (G.Box && PyObject_TypeCheck(val, (PyTypeObject*)G.Box)) {
        PyObject* v = PyObject_GetAttr(val, G.k_value);
        if (!v) return nullptr;
        PyObject* r = cpp_check_node(v, seen);
        Py_DECREF(v);
        return r;
    }
    if (G.data_types.count((PyObject*)tp)) {
        if (!seen.insert(val).second) {
            Py_INCREF(G.ok_none);
            return G.ok_none;
        }
        // Check instance-level check_constraints override safely on Python 3.12+ managed dicts
        PyObject* cc_attr = PyObject_GetAttr(val, G.k_check_constraints);
        if (cc_attr == nullptr) {
            PyErr_Clear();
        } else {
            auto cc_it = G.default_cc_fns.find((PyObject*)tp);
            PyObject* def_fn = (cc_it != G.default_cc_fns.end()) ? cc_it->second : nullptr;
            bool is_default = (def_fn != nullptr && PyMethod_Check(cc_attr) &&
                               PyMethod_GET_SELF(cc_attr) == val &&
                               PyMethod_GET_FUNCTION(cc_attr) == def_fn);
            if (!is_default && PyCallable_Check(cc_attr)) {
                PyObject* res = PyObject_CallNoArgs(cc_attr);
                Py_DECREF(cc_attr);
                return res;
            }
            Py_DECREF(cc_attr);
        }

        auto fit = G.dc_fields.find((PyObject*)tp);
        if (fit != G.dc_fields.end()) {
            // Note: NaiveDTensor stores 3 metadata fields in dc_fields; check torch_d_tensor too!
            for (PyObject* fname : fit->second) {
                PyObject* fv = get_dc_attr(val, fname);
                if (!fv) return nullptr;
                PyObject* r = cpp_check_node(fv, seen);
                Py_DECREF(fv);
                if (!r) return nullptr;
                if ((PyObject*)Py_TYPE(r) == G.Err) return r;
                Py_DECREF(r);
            }
            if ((PyObject*)tp == G.NaiveDTensor) {
                PyObject* fv = get_dc_attr(val, G.k_torch_d_tensor);
                if (!fv) return nullptr;
                PyObject* r = cpp_check_node(fv, seen);
                Py_DECREF(fv);
                if (!r) return nullptr;
                if ((PyObject*)Py_TYPE(r) == G.Err) return r;
                Py_DECREF(r);
            }
        }
        PyObject* hr = cpp_check_extra(val);
        if (!hr) return nullptr;
        if (hr != Py_None) return hr;
        Py_DECREF(hr);
    }
    Py_INCREF(G.ok_none);
    return G.ok_none;
}

static PyObject* py_check_constraints(PyObject* /*self*/, PyObject* obj) {
    if (!G.data_types.count((PyObject*)Py_TYPE(obj))) {
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }
    std::unordered_set<PyObject*> seen;
    return cpp_check_node(obj, seen);
}

// ---------------------------------------------------------------------------
// 9. Fast plan.py helpers: check_same_tensors_fast & tensor_rows_fast
// ---------------------------------------------------------------------------

static PyObject* py_tensor_rows(PyObject* /*self*/, PyObject* table) {
    PyObject* nds = get_dc_attr(table, G.k_named_d_tensors);
    if (!nds) return nullptr;
    PyObject* fast = PySequence_Fast(nds, "named_d_tensors");
    Py_DECREF(nds);
    if (!fast) return nullptr;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    PyObject* rows = PyDict_New();
    if (!rows) {
        Py_DECREF(fast);
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* nd = PySequence_Fast_GET_ITEM(fast, i);
        PyObject* tid = get_dc_attr(nd, G.k_global_tensor_id);
        if (!tid) {
            Py_DECREF(rows); Py_DECREF(fast);
            return nullptr;
        }
        if (!PyUnicode_Check(tid)) {
            Py_DECREF(tid); Py_DECREF(rows); Py_DECREF(fast);
            raise_fail_arg("tensor_ids", "tensor IDs must be strings");
            return nullptr;
        }
        int c = PyDict_Contains(rows, tid);
        if (c < 0) {
            Py_DECREF(tid); Py_DECREF(rows); Py_DECREF(fast);
            return nullptr;
        }
        if (c == 0) {
            PyObject* ord = PyLong_FromSsize_t(i);
            PyObject* tup = ord ? PyTuple_New(2) : nullptr;
            if (!tup) {
                Py_XDECREF(ord); Py_DECREF(tid); Py_DECREF(rows); Py_DECREF(fast);
                return nullptr;
            }
            PyTuple_SET_ITEM(tup, 0, ord);
            Py_INCREF(nd);
            PyTuple_SET_ITEM(tup, 1, nd);
            int rc = PyDict_SetItem(rows, tid, tup);
            Py_DECREF(tup);
            if (rc < 0) {
                Py_DECREF(tid); Py_DECREF(rows); Py_DECREF(fast);
                return nullptr;
            }
        }
        Py_DECREF(tid);
    }
    Py_DECREF(fast);
    return rows;
}

static bool validate_nonneg_shape(PyObject* shape_obj) {
    PyObject* fast = PySequence_Fast(shape_obj, "global_shape");
    if (!fast) return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    for (Py_ssize_t i = 0; i < n; ++i) {
        int64_t d = 0;
        if (!as_int64_coerce(PySequence_Fast_GET_ITEM(fast, i), d) || d < 0) {
            if (!PyErr_Occurred()) {
                std::vector<int64_t> sh;
                extract_int_seq(shape_obj, "global_shape", sh, true);
            }
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_ValueError, "invalid global_shape");
            }
            Py_DECREF(fast);
            return false;
        }
    }
    Py_DECREF(fast);
    return true;
}

static PyObject* py_check_same_tensors(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // args: (compute_view, storage_view, c_rows_dict, s_rows_dict)
    if (nargs != 4) return nullptr;
    PyObject *cv = args[0], *sv = args[1], *c_rows = args[2], *s_rows = args[3];
    PyObject* c_ids = get_dc_attr(cv, G.k_tensor_ids);
    PyObject* s_ids = get_dc_attr(sv, G.k_tensor_ids);
    if (!c_ids || !s_ids) {
        Py_XDECREF(c_ids); Py_XDECREF(s_ids);
        return nullptr;
    }
    PyObject* fc_ids = PySequence_Fast(c_ids, "tensor_ids");
    PyObject* fs_ids = PySequence_Fast(s_ids, "tensor_ids");
    Py_DECREF(c_ids); Py_DECREF(s_ids);
    if (!fc_ids || !fs_ids) {
        Py_XDECREF(fc_ids); Py_XDECREF(fs_ids);
        return nullptr;
    }
    Py_ssize_t nc = PySequence_Fast_GET_SIZE(fc_ids);
    Py_ssize_t ns = PySequence_Fast_GET_SIZE(fs_ids);
    bool same_ids = (nc == ns);
    if (same_ids) {
        for (Py_ssize_t i = 0; i < nc; ++i) {
            PyObject* a = PySequence_Fast_GET_ITEM(fc_ids, i);
            PyObject* b = PySequence_Fast_GET_ITEM(fs_ids, i);
            if (a != b && PyObject_RichCompareBool(a, b, Py_EQ) != 1) {
                same_ids = false;
                break;
            }
        }
    }
    Py_DECREF(fs_ids);
    if (!same_ids) {
        Py_DECREF(fc_ids);
        Py_RETURN_FALSE;  // caller runs Python diagnostic message formatting
    }

    for (Py_ssize_t i = 0; i < nc; ++i) {
        PyObject* tid = PySequence_Fast_GET_ITEM(fc_ids, i);
        if (!PyUnicode_Check(tid)) {
            Py_DECREF(fc_ids);
            raise_fail_arg("tensor_ids", "tensor IDs must be strings");
            return nullptr;
        }
        PyObject* c_pair = PyDict_GetItemWithError(c_rows, tid);
        PyObject* s_pair = PyDict_GetItemWithError(s_rows, tid);
        if (!c_pair || !s_pair) {
            Py_DECREF(fc_ids);
            if (PyErr_Occurred()) return nullptr;
            Py_RETURN_FALSE;  // delegate not_found error msg
        }
        PyObject* c_nd = PyTuple_GET_ITEM(c_pair, 1);
        PyObject* s_nd = PyTuple_GET_ITEM(s_pair, 1);
        bool fb1 = false, fb2 = false;
        PyObject* c_naive = unwrap_naive_owned(c_nd, fb1);
        PyObject* s_naive = c_naive ? unwrap_naive_owned(s_nd, fb2) : nullptr;
        if (fb1 || fb2 || !c_naive || !s_naive) {
            Py_XDECREF(c_naive); Py_XDECREF(s_naive);
            Py_DECREF(fc_ids);
            if (PyErr_Occurred()) return nullptr;
            Py_RETURN_FALSE;
        }
        PyObject* c_dt = get_dc_attr(c_nd, G.k_d_tensor);
        PyObject* s_dt = get_dc_attr(s_nd, G.k_d_tensor);
        bool naive_match = (c_dt == c_naive && s_dt == s_naive);
        Py_XDECREF(c_dt); Py_XDECREF(s_dt);
        if (!naive_match) {
            Py_DECREF(c_naive); Py_DECREF(s_naive);
            Py_DECREF(fc_ids);
            Py_RETURN_FALSE;
        }
        PyObject* c_meta = get_dc_attr(c_naive, G.k_global_tensor_meta);
        PyObject* s_meta = get_dc_attr(s_naive, G.k_global_tensor_meta);
        Py_DECREF(c_naive); Py_DECREF(s_naive);
        if (!c_meta || !s_meta) {
            Py_XDECREF(c_meta); Py_XDECREF(s_meta);
            Py_DECREF(fc_ids);
            Py_RETURN_FALSE;
        }
        if (c_meta != s_meta) {
            PyObject* c_sh = get_dc_attr(c_meta, G.k_global_shape);
            PyObject* s_sh = get_dc_attr(s_meta, G.k_global_shape);
            PyObject* c_ty = get_dc_attr(c_meta, G.k_dtype);
            PyObject* s_ty = get_dc_attr(s_meta, G.k_dtype);
            PyObject* c_iz = get_dc_attr(c_meta, G.k_itemsize);
            PyObject* s_iz = get_dc_attr(s_meta, G.k_itemsize);
            bool bad = (!c_sh || !s_sh || !c_ty || !s_ty || !c_iz || !s_iz);
            bool diff = false;
            if (!bad) {
                diff = ((c_ty != s_ty && PyObject_RichCompareBool(c_ty, s_ty, Py_EQ) != 1) ||
                        (c_iz != s_iz && PyObject_RichCompareBool(c_iz, s_iz, Py_EQ) != 1) ||
                        (c_sh != s_sh && PyObject_RichCompareBool(c_sh, s_sh, Py_EQ) != 1));
            }
            Py_XDECREF(c_sh); Py_XDECREF(s_sh);
            Py_XDECREF(c_ty); Py_XDECREF(s_ty);
            Py_XDECREF(c_iz); Py_XDECREF(s_iz);
            if (bad || diff) {
                std::string m = diff ? ("global_tensor_meta differs for " + utf8_str(tid) +
                                        ": " + repr_str(c_meta) + " vs " + repr_str(s_meta)) : "";
                Py_DECREF(c_meta); Py_DECREF(s_meta);
                Py_DECREF(fc_ids);
                if (diff && !PyErr_Occurred()) {
                    raise_fail_arg("global_tensor_meta", m);
                    return nullptr;
                }
                if (PyErr_Occurred()) return nullptr;
                Py_RETURN_FALSE;
            }
        }
        Py_DECREF(c_meta); Py_DECREF(s_meta);
    }
    Py_DECREF(fc_ids);

    // Check shapes across both tables
    PyObject* tables[2] = {nullptr, nullptr};
    tables[0] = get_dc_attr(cv, G.k_d_tensor_table);
    tables[1] = get_dc_attr(sv, G.k_d_tensor_table);
    for (int t = 0; t < 2; ++t) {
        if (!tables[t]) {
            Py_XDECREF(tables[0]); Py_XDECREF(tables[1]);
            return nullptr;
        }
        PyObject* nds = get_dc_attr(tables[t], G.k_named_d_tensors);
        Py_DECREF(tables[t]);
        if (!nds) {
            if (t == 0) Py_DECREF(tables[1]);
            return nullptr;
        }
        PyObject* fast = PySequence_Fast(nds, "named_d_tensors");
        Py_DECREF(nds);
        if (!fast) {
            if (t == 0) Py_DECREF(tables[1]);
            return nullptr;
        }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* nd = PySequence_Fast_GET_ITEM(fast, i);
            bool fb = false;
            PyObject* naive = unwrap_naive_owned(nd, fb);
            if (fb || !naive) {
                Py_XDECREF(naive);
                Py_DECREF(fast);
                if (t == 0) Py_DECREF(tables[1]);
                if (PyErr_Occurred()) return nullptr;
                Py_RETURN_FALSE;
            }
            PyObject* meta = get_dc_attr(naive, G.k_global_tensor_meta);
            Py_DECREF(naive);
            PyObject* sh = meta ? get_dc_attr(meta, G.k_global_shape) : nullptr;
            Py_XDECREF(meta);
            if (!sh) {
                Py_DECREF(fast);
                if (t == 0) Py_DECREF(tables[1]);
                Py_RETURN_FALSE;
            }
            bool ok_s = validate_nonneg_shape(sh);
            Py_DECREF(sh);
            if (!ok_s) {
                Py_DECREF(fast);
                if (t == 0) Py_DECREF(tables[1]);
                return nullptr;
            }
        }
        Py_DECREF(fast);
    }
    Py_RETURN_TRUE;
}

// ---------------------------------------------------------------------------
// 10. Fused C++ build_payload_index (core & gdtensor_conn)
// ---------------------------------------------------------------------------

struct ColEntry {
    int64_t rank;
    PyObject* obj;   // Box or Ownership (owned ref)
    int64_t nbytes;  // numel (for core) or numel*itemsize (actually store numel here)
};

struct PyRefVecGuard {
    std::vector<PyObject*> objs;
    ~PyRefVecGuard() {
        for (PyObject* p : objs) Py_XDECREF(p);
    }
    void push(PyObject* p) {
        if (p) objs.push_back(p);
    }
};

struct BoxInternKey {
    std::vector<int64_t> vals;  // tshape + lo + hi
    bool operator==(const BoxInternKey& o) const { return vals == o.vals; }
};
struct BoxInternHash {
    size_t operator()(const BoxInternKey& k) const noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)k.vals.size();
        for (int64_t v : k.vals) h = splitmix64(h ^ (uint64_t)v);
        return (size_t)h;
    }
};
using BoxInternMap = std::unordered_map<BoxInternKey, PyObject*, BoxInternHash>;

static std::string pos_key_str(PyObject* pos) {
    PyObject* tid = get_dc_attr(pos, G.k_tensor_id);
    PyObject* rk = get_dc_attr(pos, G.k_rank);
    std::string out = "(" + (tid ? repr_str(tid) : "?") + ", " + (rk ? repr_str(rk) : "?") + ")";
    Py_XDECREF(tid);
    Py_XDECREF(rk);
    return out;
}

// Compute columns into vector<ColEntry> for either Core Box or Conn Ownership
static bool compute_row_columns(PyObject* nd, bool is_conn, PyObject* fallback_fn,
                                std::vector<ColEntry>& out_cols, bool& disjoint_out,
                                PyObject*& tid_out, int64_t& itemsize_out,
                                PyRefVecGuard& guard, BoxInternMap* intern_cache = nullptr) {
    out_cols.clear();
    disjoint_out = true;
    PyObject* tid = get_dc_attr(nd, G.k_global_tensor_id);
    if (!tid) return false;
    tid_out = tid;
    guard.push(tid);

    bool fb = false;
    PyObject* naive = unwrap_naive_owned(nd, fb);
    if (!fb && naive) {
        PyObject* meta = get_dc_attr(naive, G.k_global_tensor_meta);
        PyObject* pl_obj = get_dc_attr(naive, G.k_placements);
        PyObject* mesh = get_dc_attr(naive, G.k_mesh);
        Py_DECREF(naive);
        if (!meta || !pl_obj || !mesh) {
            Py_XDECREF(meta); Py_XDECREF(pl_obj); Py_XDECREF(mesh);
            return false;
        }
        PyObject* gshape_obj = get_dc_attr(meta, G.k_global_shape);
        PyObject* isz_obj = get_dc_attr(meta, G.k_itemsize);
        Py_DECREF(meta);
        if (!gshape_obj || !isz_obj) {
            Py_XDECREF(gshape_obj); Py_XDECREF(isz_obj);
            Py_DECREF(pl_obj); Py_DECREF(mesh);
            return false;
        }
        bool ok_isz = as_int64_coerce(isz_obj, itemsize_out);
        Py_DECREF(isz_obj);
        if (!ok_isz) {
            Py_DECREF(gshape_obj); Py_DECREF(pl_obj); Py_DECREF(mesh);
            PyErr_SetString(PyExc_TypeError, "itemsize must be int");
            return false;
        }
        std::vector<int64_t> tshape;
        bool ok_sh = extract_int_seq(gshape_obj, "global_shape", tshape, true, is_conn);
        Py_DECREF(gshape_obj);
        std::vector<PlacementInfo> pls;
        bool ok_pl = ok_sh && extract_placements(pl_obj, pls, is_conn);
        Py_DECREF(pl_obj);
        if (!ok_pl) {
            Py_DECREF(mesh);
            return false;
        }

        int64_t fast_w = 0;
        std::vector<int64_t> fast_mshape;
        FastMeshKind fkind = recognize_fast_arranged_mesh(mesh, fast_w, fast_mshape);
        bool use_fast = is_conn
            ? (fkind != FastMeshKind::NONE)
            : (fkind == FastMeshKind::STORAGE_ARRANGED_2D ||
               fkind == FastMeshKind::STORAGE_ARRANGED_1D_RESHAPED);
        if (use_fast) {
            Py_DECREF(mesh);
            PyObject* shape_tup = make_int_tuple(tshape);
            if (!shape_tup) return false;
            std::vector<int64_t> coords(fast_mshape.size(), 0), lo, hi;
            size_t rdim = fast_mshape.size() - 1;
            out_cols.reserve((size_t)fast_w);
            for (int64_t r = 0; r < fast_w; ++r) {
                coords[rdim] = r;
                if (!compute_box_at(pls, tshape, fast_mshape, coords, lo, hi, is_conn)) {
                    Py_DECREF(shape_tup);
                    return false;
                }
                int64_t numel = 1;
                for (size_t d = 0; d < tshape.size(); ++d) {
                    int64_t ext = hi[d] - lo[d];
                    if (ext <= 0) {
                        numel = 0;
                        break;
                    }
                    numel *= ext;
                }
                if (numel > 0) {
                    PyObject* obj = nullptr;
                    if (intern_cache) {
                        BoxInternKey bk;
                        bk.vals.reserve(tshape.size() * 3);
                        bk.vals.insert(bk.vals.end(), tshape.begin(), tshape.end());
                        bk.vals.insert(bk.vals.end(), lo.begin(), lo.end());
                        bk.vals.insert(bk.vals.end(), hi.begin(), hi.end());
                        auto bit = intern_cache->find(bk);
                        if (bit != intern_cache->end()) {
                            obj = bit->second;
                        } else {
                            obj = is_conn ? make_ownership_raw(shape_tup, lo, hi)
                                          : make_box_raw(shape_tup, lo, hi);
                            if (!obj) {
                                Py_DECREF(shape_tup);
                                return false;
                            }
                            guard.push(obj);
                            intern_cache->emplace(std::move(bk), obj);
                        }
                    } else {
                        obj = is_conn ? make_ownership_raw(shape_tup, lo, hi)
                                      : make_box_raw(shape_tup, lo, hi);
                        if (!obj) {
                            Py_DECREF(shape_tup);
                            return false;
                        }
                        guard.push(obj);
                    }
                    out_cols.push_back({r, obj, numel});
                }
            }
            Py_DECREF(shape_tup);
            if (!is_conn && out_cols.size() > 1) {
                for (size_t d = 0; d < pls.size(); ++d) {
                    if (fast_mshape[d] > 1 && pls[d].kind != 1) {
                        disjoint_out = false;
                        break;
                    }
                }
            }
            return true;
        }
        Py_DECREF(mesh);
    }

    // Fallback to Python per-row callable for exotic Reshaped/Literal/Sliced tensor meshes
    if (!fallback_fn || fallback_fn == Py_None) {
        PyErr_SetString(PyExc_RuntimeError, "missing Python fallback for compute_row_columns");
        return false;
    }
    PyObject* res = PyObject_CallFunctionObjArgs(fallback_fn, nd, nullptr);
    if (!res) return false;
    PyObject* col_dict = nullptr;
    if (is_conn) {
        // fallback_fn returns (dict, itemsize)
        if (!PyTuple_CheckExact(res) || PyTuple_GET_SIZE(res) != 2) {
            Py_DECREF(res);
            PyErr_SetString(PyExc_TypeError, "conn fallback must return (dict, itemsize)");
            return false;
        }
        col_dict = PyTuple_GET_ITEM(res, 0);
        if (!as_int64_coerce(PyTuple_GET_ITEM(res, 1), itemsize_out)) {
            Py_DECREF(res);
            return false;
        }
    } else {
        // fallback_fn returns (dict, disjoint, itemsize)
        if (!PyTuple_CheckExact(res) || PyTuple_GET_SIZE(res) != 3) {
            Py_DECREF(res);
            PyErr_SetString(PyExc_TypeError, "core fallback must return (dict, disjoint, itemsize)");
            return false;
        }
        col_dict = PyTuple_GET_ITEM(res, 0);
        disjoint_out = PyObject_IsTrue(PyTuple_GET_ITEM(res, 1)) == 1;
        if (!as_int64_coerce(PyTuple_GET_ITEM(res, 2), itemsize_out)) {
            Py_DECREF(res);
            return false;
        }
    }
    PyObject *rk_o = nullptr, *val_o = nullptr;
    Py_ssize_t p = 0;
    while (PyDict_Next(col_dict, &p, &rk_o, &val_o)) {
        int64_t rk = 0;
        if (!as_int64(rk_o, rk)) {
            Py_DECREF(res);
            return false;
        }
        PyObject* numel_o = PyObject_GetAttrString(val_o, "numel");
        int64_t numel = 0;
        bool ok_n = numel_o && as_int64(numel_o, numel);
        Py_XDECREF(numel_o);
        if (!ok_n) {
            Py_DECREF(res);
            return false;
        }
        Py_INCREF(val_o);
        guard.push(val_o);
        out_cols.push_back({rk, val_o, numel});
    }
    Py_DECREF(res);
    std::sort(out_cols.begin(), out_cols.end(),
              [](const ColEntry& a, const ColEntry& b) { return a.rank < b.rank; });
    return true;
}

static PyObject* py_build_payload_index(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // args: (table, layout, SlotPayloadCls, FilePayloadCls, PayloadIndexCls, fallback_cols_fn, fallback_cells_fn)
    if (nargs != 7) return nullptr;
    PyObject *table = args[0], *layout = args[1];
    PyObject *SlotCls = args[2], *FileCls = args[3], *IndexCls = args[4];
    PyObject *fb_cols = args[5], *fb_cells = args[6];

    PyObject* named_list = get_dc_attr(table, G.k_named_d_tensors);
    if (!named_list) return nullptr;
    PyObject* fast_nds = PySequence_Fast(named_list, "named_d_tensors");
    Py_DECREF(named_list);
    if (!fast_nds) return nullptr;
    Py_ssize_t N = PySequence_Fast_GET_SIZE(fast_nds);

    PyRefVecGuard guard;
    BoxInternMap box_intern;
    std::vector<std::vector<ColEntry>> cols_by_row((size_t)N);
    std::vector<PyObject*> table_ids((size_t)N);
    std::vector<int64_t> itemsizes((size_t)N);
    std::vector<uint8_t> disjoint_flags((size_t)N);

    PyObject* disjoint_tensors = PySet_New(nullptr);
    PyObject* table_ids_set = PySet_New(nullptr);
    if (!disjoint_tensors || !table_ids_set) {
        Py_XDECREF(disjoint_tensors); Py_XDECREF(table_ids_set);
        Py_DECREF(fast_nds);
        return nullptr;
    }

    for (Py_ssize_t t = 0; t < N; ++t) {
        PyObject* nd = PySequence_Fast_GET_ITEM(fast_nds, t);
        bool dj = true;
        if (!compute_row_columns(nd, false, fb_cols, cols_by_row[(size_t)t], dj,
                                 table_ids[(size_t)t], itemsizes[(size_t)t], guard, &box_intern)) {
            Py_DECREF(disjoint_tensors); Py_DECREF(table_ids_set);
            Py_DECREF(fast_nds);
            return nullptr;
        }
        disjoint_flags[(size_t)t] = dj ? 1 : 0;
        if (dj && PySet_Add(disjoint_tensors, table_ids[(size_t)t]) < 0) {
            Py_DECREF(disjoint_tensors); Py_DECREF(table_ids_set);
            Py_DECREF(fast_nds);
            return nullptr;
        }
        if (PySet_Add(table_ids_set, table_ids[(size_t)t]) < 0) {
            Py_DECREF(disjoint_tensors); Py_DECREF(table_ids_set);
            Py_DECREF(fast_nds);
            return nullptr;
        }
    }
    Py_DECREF(fast_nds);
    bool unique_table_ids = (PySet_GET_SIZE(table_ids_set) == N);
    if (!unique_table_ids) {
        PySet_Clear(disjoint_tensors);
    }
    Py_DECREF(table_ids_set);

    // Map table_ids -> order once for pos_by_tw key reuse
    std::unordered_map<PyObject*, Py_ssize_t> tid_ptr_to_order;
    std::unordered_map<std::string, Py_ssize_t> tid_str_to_order;
    if (unique_table_ids) {
        tid_ptr_to_order.reserve((size_t)N);
        for (Py_ssize_t t = 0; t < N; ++t) {
            tid_ptr_to_order.emplace(table_ids[(size_t)t], t);
        }
    }

    // Validate all tensor_entries[*].tensor_ids == table_ids (once per id(labels)) & collect existing pos keys!
    PyObject* entries = get_dc_attr(layout, G.k_tensor_entries);
    PyObject* fpaths = get_dc_attr(layout, G.k_file_paths);
    if (!entries || !fpaths) {
        Py_XDECREF(entries); Py_XDECREF(fpaths);
        Py_DECREF(disjoint_tensors);
        return nullptr;
    }
    std::unordered_map<uint64_t, std::pair<PyObject*, PyObject*>> pos_by_tw;  // (t<<32)|w -> (pos, lst)
    if (unique_table_ids) pos_by_tw.reserve((size_t)PyDict_GET_SIZE(entries));
    {
        std::unordered_set<PyObject*> checked_lbl_ptrs;
        PyObject *pos = nullptr, *lst = nullptr;
        Py_ssize_t p = 0;
        while (PyDict_Next(entries, &p, &pos, &lst)) {
            if (unique_table_ids) {
                PyObject* ptid = get_dc_attr(pos, G.k_tensor_id);
                PyObject* prk = get_dc_attr(pos, G.k_rank);
                if (ptid && prk) {
                    int64_t w = 0;
                    if (as_int64(prk, w) && w >= 0 && w <= 0x7FFFFFFFLL) {
                        auto tit = tid_ptr_to_order.find(ptid);
                        Py_ssize_t t_ord = -1;
                        if (tit != tid_ptr_to_order.end()) {
                            t_ord = tit->second;
                        } else if (PyUnicode_Check(ptid)) {
                            if (tid_str_to_order.empty()) {
                                tid_str_to_order.reserve((size_t)N);
                                for (Py_ssize_t i = 0; i < N; ++i) {
                                    tid_str_to_order.emplace(utf8_str(table_ids[(size_t)i]), i);
                                }
                            }
                            auto sit = tid_str_to_order.find(utf8_str(ptid));
                            if (sit != tid_str_to_order.end()) t_ord = sit->second;
                        }
                        if (t_ord >= 0 && t_ord <= 0x7FFFFFFFLL) {
                            pos_by_tw[((uint64_t)t_ord << 32) | (uint64_t)w] = {pos, lst};
                        }
                    }
                }
                Py_XDECREF(ptid);
                Py_XDECREF(prk);
            }
            PyObject* labels = get_dc_attr(lst, G.k_tensor_ids);
            if (!labels) {
                Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            if (checked_lbl_ptrs.insert(labels).second) {
                if (!validate_labels_values_cpp(labels)) {
                    Py_DECREF(labels); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
                    return nullptr;
                }
                PyObject* fast_l = PySequence_Fast(labels, "tensor_ids");
                Py_DECREF(labels);
                if (!fast_l) {
                    Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
                    return nullptr;
                }
                bool match = (PySequence_Fast_GET_SIZE(fast_l) == N);
                if (match) {
                    for (Py_ssize_t i = 0; i < N; ++i) {
                        PyObject* x = PySequence_Fast_GET_ITEM(fast_l, i);
                        if (x != table_ids[(size_t)i] &&
                            PyObject_RichCompareBool(x, table_ids[(size_t)i], Py_EQ) != 1) {
                            match = false;
                            break;
                        }
                    }
                }
                Py_DECREF(fast_l);
                if (!match) {
                    Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
                    raise_fail_arg("tensor_ids", "labels order != DTensorTable header order");
                    return nullptr;
                }
            } else {
                Py_DECREF(labels);
            }
        }
    }

    PyObject* ul_args[2] = {layout, table};
    PyObject* lists = py_unique_lists(nullptr, ul_args, 2);
    if (!lists) {
        Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
        return nullptr;
    }

    // grouped_file_paths(layout) in C++
    PyObject* paths = PyDict_New();
    if (!paths) {
        Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
        return nullptr;
    }
    {
        std::unordered_set<PyObject*> seen_lst_ids;
        PyObject *fp_pos = nullptr, *fp_path = nullptr;
        Py_ssize_t p = 0;
        while (PyDict_Next(fpaths, &p, &fp_pos, &fp_path)) {
            PyObject* lst = PyDict_GetItemWithError(entries, fp_pos);
            if (!lst && PyErr_Occurred()) {
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            PyObject* lst_key = lst ? lst : Py_None;
            if (!seen_lst_ids.insert(lst_key).second) continue;
            if (lst != nullptr) {
                PyObject* labels = get_dc_attr(lst, G.k_tensor_ids);
                if (!labels || !validate_labels_values_cpp(labels)) {
                    Py_XDECREF(labels);
                    Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
                    return nullptr;
                }
                Py_DECREF(labels);
            }
            PyObject* rec = PyTuple_New(2);
            if (!rec) {
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            Py_INCREF(fp_pos); Py_INCREF(fp_path);
            PyTuple_SET_ITEM(rec, 0, fp_pos);
            PyTuple_SET_ITEM(rec, 1, fp_path);
            PyObject* ins = PyDict_SetDefault(paths, lst_key, rec);
            Py_DECREF(rec);
            if (!ins) {
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(fpaths); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
        }
    }
    Py_DECREF(fpaths);

    struct FileRecord {
        PyObject* leader;
        PyObject* lst;
        PyObject* fp_key;
        PyObject* path_obj;
        std::string path_str;
    };
    std::vector<FileRecord> records;
    records.reserve((size_t)PyDict_GET_SIZE(lists));
    {
        PyObject *leader = nullptr, *lst = nullptr;
        Py_ssize_t p = 0;
        while (PyDict_Next(lists, &p, &leader, &lst)) {
            PyObject* rec = PyDict_GetItemWithError(paths, lst);
            if (!rec) {
                if (!PyErr_Occurred()) {
                    PyObject* lk = PyUnicode_FromString("leader");
                    if (lk) {
                        raise_fail_not_found("file_paths", lk, "physical list has no file path");
                        Py_DECREF(lk);
                    }
                }
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            PyObject* fp_key = PyTuple_GET_ITEM(rec, 0);
            PyObject* fp_path = PyTuple_GET_ITEM(rec, 1);
            records.push_back({leader, lst, fp_key, fp_path, utf8_str(fp_path)});
        }
    }
    std::sort(records.begin(), records.end(), [](const FileRecord& a, const FileRecord& b) {
        return a.path_str < b.path_str;
    });

    PyObject* files = PyDict_New();
    PyObject* slots = PyDict_New();
    if (!files || !slots) {
        Py_XDECREF(files); Py_XDECREF(slots);
        Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
        return nullptr;
    }

    struct EntryPairHash {
        size_t operator()(const std::pair<PyObject*, PyObject*>& p) const noexcept {
            return std::hash<PyObject*>{}(p.first) ^ (std::hash<PyObject*>{}(p.second) << 1);
        }
    };
    std::unordered_map<std::pair<PyObject*, PyObject*>, bool, EntryPairHash> entry_matches;
    std::vector<std::tuple<int64_t, Py_ssize_t, PyObject*>> all_slot_pos;  // (rank, t, pos_owned via slots)

    std::vector<CellTW> cells;
    for (const auto& rec : records) {
        int key_eq = (rec.fp_key == rec.leader) ? 1 : PyObject_RichCompareBool(rec.fp_key, rec.leader, Py_EQ);
        if (key_eq != 1) {
            if (key_eq >= 0) {
                raise_fail_arg("file_paths",
                    "file_paths key " + pos_key_str(rec.fp_key) + " is not the leader " + pos_key_str(rec.leader));
            }
            Py_DECREF(files); Py_DECREF(slots);
            Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
            return nullptr;
        }
        PyObject* fp_slots = nullptr;
        PyObject* fp = make_core_file_raw(FileCls, rec.path_obj, rec.leader, fp_slots);
        if (!fp) {
            Py_DECREF(files); Py_DECREF(slots);
            Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
            return nullptr;
        }

        bool fb = false;
        if (!eval_disjoint_list_cells(rec.lst, cells, fb, true)) {
            Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
            Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
            return nullptr;
        }
        if (fb) {
            PyObject* py_c = PyObject_CallFunctionObjArgs(fb_cells, rec.lst, nullptr);
            if (!py_c) {
                Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            cells.clear();
            Py_ssize_t nc = PyList_GET_SIZE(py_c);
            for (Py_ssize_t ci = 0; ci < nc; ++ci) {
                PyObject* item = PyList_GET_ITEM(py_c, ci);
                int64_t t_v = 0, w_v = 0;
                as_int64(PyTuple_GET_ITEM(item, 0), t_v);
                as_int64(PyTuple_GET_ITEM(item, 1), w_v);
                cells.push_back({t_v, w_v});
            }
            Py_DECREF(py_c);
        }

        int64_t off = 0;
        for (const auto& cell : cells) {
            if (cell.t < 0 || cell.t >= N) continue;
            const auto& row_cols = cols_by_row[(size_t)cell.t];
            auto cit = std::lower_bound(row_cols.begin(), row_cols.end(), cell.w,
                                        [](const ColEntry& e, int64_t w) { return e.rank < w; });
            if (cit == row_cols.end() || cit->rank != cell.w) continue;

            PyObject* pos = nullptr;
            PyObject* entry = nullptr;
            bool pos_owned = false;
            if (unique_table_ids && cell.w >= 0 && cell.w <= 0x7FFFFFFFLL && cell.t <= 0x7FFFFFFFLL) {
                uint64_t pk = ((uint64_t)cell.t << 32) | (uint64_t)cell.w;
                auto pit = pos_by_tw.find(pk);
                if (pit != pos_by_tw.end()) {
                    pos = pit->second.first;
                    entry = pit->second.second;
                }
            }
            if (!pos) {
                PyObject* w_obj = PyLong_FromLongLong(cell.w);
                pos = w_obj ? make_pos_raw(table_ids[(size_t)cell.t], w_obj) : nullptr;
                Py_XDECREF(w_obj);
                if (!pos) {
                    Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
                    Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                    return nullptr;
                }
                pos_owned = true;
                entry = PyDict_GetItemWithError(entries, pos);
                if (!entry && PyErr_Occurred()) {
                    Py_DECREF(pos);
                    Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
                    Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                    return nullptr;
                }
            }

            bool matches = false;
            if (entry == rec.lst) {
                matches = true;
            } else if (entry != nullptr) {
                auto key = std::make_pair(entry, rec.lst);
                auto mit = entry_matches.find(key);
                if (mit != entry_matches.end()) {
                    matches = mit->second;
                } else {
                    int eq = PyObject_RichCompareBool(entry, rec.lst, Py_EQ);
                    if (eq < 0) {
                        if (pos_owned) Py_DECREF(pos);
                        Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
                        Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                        return nullptr;
                    }
                    matches = (eq == 1);
                    entry_matches.emplace(key, matches);
                }
            }
            if (!matches) {
                std::string m = "nonempty slot " + pos_key_str(pos) + " has no matching entry";
                if (pos_owned) Py_DECREF(pos);
                Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                raise_fail_arg("tensor_entries", m);
                return nullptr;
            }

            int dup = PyDict_Contains(slots, pos);
            if (dup != 0) {
                if (dup > 0) {
                    raise_fail_arg("tensor_entries", "nonempty slot " + pos_key_str(pos) + " is covered twice");
                }
                if (pos_owned) Py_DECREF(pos);
                Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                return nullptr;
            }

            int64_t isz = itemsizes[(size_t)cell.t];
            int64_t nb = cit->nbytes * isz;
            PyObject* t_obj = PyLong_FromLongLong(cell.t);
            PyObject* isz_o = t_obj ? PyLong_FromLongLong(isz) : nullptr;
            PyObject* off_o = isz_o ? PyLong_FromLongLong(off) : nullptr;
            PyObject* nb_o = off_o ? PyLong_FromLongLong(nb) : nullptr;
            PyObject* sp = nb_o
                ? make_core_slot_raw(SlotCls, pos, t_obj, cit->obj, isz_o, off_o, nb_o)
                : nullptr;
            Py_XDECREF(t_obj); Py_XDECREF(isz_o); Py_XDECREF(off_o); Py_XDECREF(nb_o);
            if (!sp) {
                if (pos_owned) Py_DECREF(pos);
                Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            off += nb;
            int rc1 = PyList_Append(fp_slots, sp);
            PyObject* slot_pair = PyTuple_New(2);
            if (rc1 < 0 || !slot_pair) {
                Py_XDECREF(slot_pair); Py_DECREF(sp);
                if (pos_owned) Py_DECREF(pos);
                Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            Py_INCREF(rec.path_obj);
            PyTuple_SET_ITEM(slot_pair, 0, rec.path_obj);
            PyTuple_SET_ITEM(slot_pair, 1, sp);  // steals sp
            int rc2 = PyDict_SetItem(slots, pos, slot_pair);
            Py_DECREF(slot_pair);
            if (rc2 < 0) {
                if (pos_owned) Py_DECREF(pos);
                Py_DECREF(fp_slots); Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
                Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            all_slot_pos.emplace_back(cell.w, cell.t, pos);  // slots dict keeps pos alive until PayloadIndex destruction
            if (pos_owned) Py_DECREF(pos);
        }
        Py_DECREF(fp_slots);

        int has_file = PyDict_Contains(files, rec.path_obj);
        if (has_file != 0) {
            if (has_file > 0) {
                raise_fail_arg("file_paths", "two lists map to one path " + rec.path_str);
            }
            Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
            Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
            return nullptr;
        }
        if (PyDict_SetItem(files, rec.path_obj, fp) < 0) {
            Py_DECREF(fp); Py_DECREF(files); Py_DECREF(slots);
            Py_DECREF(paths); Py_DECREF(lists); Py_DECREF(entries); Py_DECREF(disjoint_tensors);
            return nullptr;
        }
        Py_DECREF(fp);
    }
    Py_DECREF(paths);
    Py_DECREF(lists);
    Py_DECREF(entries);

    // Build by_tensor sorted by rank (preserve dict iteration tie order via stable_sort on rank)
    std::stable_sort(all_slot_pos.begin(), all_slot_pos.end(),
                     [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
    PyObject* by_tensor = PyDict_New();
    if (!by_tensor) {
        Py_DECREF(files); Py_DECREF(slots); Py_DECREF(disjoint_tensors);
        return nullptr;
    }
    for (const auto& item : all_slot_pos) {
        Py_ssize_t t = std::get<1>(item);
        PyObject* pos = std::get<2>(item);
        PyObject* lst_p = PyDict_GetItemWithError(by_tensor, table_ids[(size_t)t]);
        if (lst_p == nullptr) {
            if (PyErr_Occurred()) {
                Py_DECREF(by_tensor); Py_DECREF(files); Py_DECREF(slots); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            lst_p = PyList_New(1);
            if (!lst_p) {
                Py_DECREF(by_tensor); Py_DECREF(files); Py_DECREF(slots); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
            Py_INCREF(pos);
            PyList_SET_ITEM(lst_p, 0, pos);
            int rc = PyDict_SetItem(by_tensor, table_ids[(size_t)t], lst_p);
            Py_DECREF(lst_p);
            if (rc < 0) {
                Py_DECREF(by_tensor); Py_DECREF(files); Py_DECREF(slots); Py_DECREF(disjoint_tensors);
                return nullptr;
            }
        } else if (PyList_Append(lst_p, pos) < 0) {
            Py_DECREF(by_tensor); Py_DECREF(files); Py_DECREF(slots); Py_DECREF(disjoint_tensors);
            return nullptr;
        }
    }

    PyObject* idx = PyObject_CallFunctionObjArgs(IndexCls, files, slots, disjoint_tensors, by_tensor, nullptr);
    Py_DECREF(by_tensor);
    Py_DECREF(files);
    Py_DECREF(slots);
    Py_DECREF(disjoint_tensors);
    return idx;
}

static PyObject* py_conn_build_payload_index(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // args: (table, layout, SlotPayloadCls, FilePayloadCls, PayloadIndexCls, leader_fn, fallback_cols_fn)
    if (nargs != 7) return nullptr;
    PyObject *table = args[0], *layout = args[1];
    PyObject *SlotCls = args[2], *FileCls = args[3], *IndexCls = args[4];
    PyObject *leader_fn = args[5], *fb_cols = args[6];

    PyObject* named_list = get_dc_attr(table, G.k_named_d_tensors);
    if (!named_list) return nullptr;
    PyObject* fast_nds = PySequence_Fast(named_list, "named_d_tensors");
    Py_DECREF(named_list);
    if (!fast_nds) return nullptr;
    Py_ssize_t N = PySequence_Fast_GET_SIZE(fast_nds);

    PyRefVecGuard guard;
    BoxInternMap own_intern;
    std::vector<std::vector<ColEntry>> cols_by_row((size_t)N);
    std::vector<PyObject*> table_ids((size_t)N);
    std::vector<int64_t> itemsizes((size_t)N);

    for (Py_ssize_t t = 0; t < N; ++t) {
        PyObject* nd = PySequence_Fast_GET_ITEM(fast_nds, t);
        bool dj = true;
        if (!compute_row_columns(nd, true, fb_cols, cols_by_row[(size_t)t], dj,
                                 table_ids[(size_t)t], itemsizes[(size_t)t], guard, &own_intern)) {
            Py_DECREF(fast_nds);
            return nullptr;
        }
    }
    Py_DECREF(fast_nds);

    std::unordered_map<PyObject*, Py_ssize_t> tid_ptr_to_order;
    std::unordered_map<std::string, Py_ssize_t> tid_str_to_order;
    tid_ptr_to_order.reserve((size_t)N);
    bool unique_table_ids = true;
    for (Py_ssize_t t = 0; t < N; ++t) {
        if (!tid_ptr_to_order.emplace(table_ids[(size_t)t], t).second) {
            unique_table_ids = false;
            break;
        }
    }

    PyObject* entries = get_dc_attr(layout, G.k_tensor_entries);
    PyObject* fpaths = get_dc_attr(layout, G.k_file_paths);
    if (!entries || !fpaths) {
        Py_XDECREF(entries); Py_XDECREF(fpaths);
        return nullptr;
    }

    // Check labels once per id(labels) & collect existing pos keys
    std::unordered_map<uint64_t, std::pair<PyObject*, PyObject*>> pos_by_tw;
    if (unique_table_ids) pos_by_tw.reserve((size_t)PyDict_GET_SIZE(entries));
    {
        std::unordered_set<PyObject*> checked_lbls;
        PyObject *p_k = nullptr, *p_v = nullptr;
        Py_ssize_t p = 0;
        while (PyDict_Next(entries, &p, &p_k, &p_v)) {
            if (unique_table_ids && p_v != Py_None) {
                PyObject* ptid = get_dc_attr(p_k, G.k_tensor_id);
                PyObject* prk = get_dc_attr(p_k, G.k_rank);
                if (ptid && prk) {
                    int64_t w = 0;
                    if (as_int64(prk, w) && w >= 0 && w <= 0x7FFFFFFFLL) {
                        auto tit = tid_ptr_to_order.find(ptid);
                        Py_ssize_t t_ord = -1;
                        if (tit != tid_ptr_to_order.end()) {
                            t_ord = tit->second;
                        } else if (PyUnicode_Check(ptid)) {
                            if (tid_str_to_order.empty()) {
                                tid_str_to_order.reserve((size_t)N);
                                for (Py_ssize_t i = 0; i < N; ++i) {
                                    tid_str_to_order.emplace(utf8_str(table_ids[(size_t)i]), i);
                                }
                            }
                            auto sit = tid_str_to_order.find(utf8_str(ptid));
                            if (sit != tid_str_to_order.end()) t_ord = sit->second;
                        }
                        if (t_ord >= 0 && t_ord <= 0x7FFFFFFFLL) {
                            pos_by_tw[((uint64_t)t_ord << 32) | (uint64_t)w] = {p_k, p_v};
                        }
                    }
                }
                Py_XDECREF(ptid);
                Py_XDECREF(prk);
            }
            if (p_v == Py_None) continue;
            PyObject* labels = get_dc_attr(p_v, G.k_tensor_ids);
            if (!labels) {
                Py_DECREF(entries); Py_DECREF(fpaths);
                return nullptr;
            }
            if (checked_lbls.insert(labels).second) {
                if (!validate_labels_values_cpp(labels, true)) {
                    Py_DECREF(labels); Py_DECREF(entries); Py_DECREF(fpaths);
                    return nullptr;
                }
            }
            Py_DECREF(labels);
        }
    }

    // _file_paths_by_list
    PyObject* paths = PyDict_New();
    if (!paths) {
        Py_DECREF(entries); Py_DECREF(fpaths);
        return nullptr;
    }
    {
        PyObject *fp_pos = nullptr, *fp_path = nullptr;
        Py_ssize_t p = 0;
        while (PyDict_Next(fpaths, &p, &fp_pos, &fp_path)) {
            PyObject* grp = PyDict_GetItemWithError(entries, fp_pos);
            if (!grp && PyErr_Occurred()) {
                Py_DECREF(paths); Py_DECREF(entries); Py_DECREF(fpaths);
                return nullptr;
            }
            PyObject* grp_key = grp ? grp : Py_None;
            if (PyDict_Contains(paths, grp_key) == 0) {
                PyObject* tup = PyTuple_New(2);
                if (!tup) {
                    Py_DECREF(paths); Py_DECREF(entries); Py_DECREF(fpaths);
                    return nullptr;
                }
                Py_INCREF(fp_path); Py_INCREF(Py_None);
                PyTuple_SET_ITEM(tup, 0, fp_path);
                PyTuple_SET_ITEM(tup, 1, Py_None);
                int rc = PyDict_SetItem(paths, grp_key, tup);
                Py_DECREF(tup);
                if (rc < 0) {
                    Py_DECREF(paths); Py_DECREF(entries); Py_DECREF(fpaths);
                    return nullptr;
                }
            }
        }
    }
    Py_DECREF(fpaths);

    struct CachedFileState {
        PyObject* fp;         // owned by files dict
        PyObject* path_obj;   // borrowed from fp
        PyObject* fp_slots;   // new ref (released at end)
        PyObject* fp_starts;  // new ref (released at end)
        int64_t size = 0;
    };
    std::unordered_map<PyObject*, CachedFileState> by_identity;
    PyObject* files = PyDict_New();
    PyObject* slots = PyDict_New();
    if (!files || !slots) {
        Py_XDECREF(files); Py_XDECREF(slots);
        Py_DECREF(paths); Py_DECREF(entries);
        return nullptr;
    }

    auto cleanup_cached_refs = [&]() {
        for (auto& kv : by_identity) {
            Py_XDECREF(kv.second.fp_slots);
            Py_XDECREF(kv.second.fp_starts);
        }
    };

    for (Py_ssize_t order = 0; order < N; ++order) {
        PyObject* tid = table_ids[(size_t)order];
        int64_t isz = itemsizes[(size_t)order];
        PyObject* order_o = PyLong_FromSsize_t(order);
        PyObject* isz_o = PyLong_FromLongLong(isz);
        if (!order_o || !isz_o) {
            Py_XDECREF(order_o); Py_XDECREF(isz_o);
            cleanup_cached_refs();
            Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
            return nullptr;
        }
        for (const auto& col : cols_by_row[(size_t)order]) {
            PyObject* pos = nullptr;
            PyObject* grp = nullptr;
            bool pos_owned = false;
            if (unique_table_ids && col.rank >= 0 && col.rank <= 0x7FFFFFFFLL && order <= 0x7FFFFFFFLL) {
                uint64_t pk = ((uint64_t)order << 32) | (uint64_t)col.rank;
                auto pit = pos_by_tw.find(pk);
                if (pit != pos_by_tw.end()) {
                    pos = pit->second.first;
                    grp = pit->second.second;
                }
            }
            if (!pos) {
                PyObject* rk_o = PyLong_FromLongLong(col.rank);
                pos = rk_o ? make_pos_raw(tid, rk_o) : nullptr;
                Py_XDECREF(rk_o);
                if (!pos) {
                    Py_DECREF(order_o); Py_DECREF(isz_o);
                    cleanup_cached_refs();
                    Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                    return nullptr;
                }
                pos_owned = true;
                grp = PyDict_GetItemWithError(entries, pos);
            }
            if (!grp || grp == Py_None) {
                if (!PyErr_Occurred()) {
                    PyObject* k_tup = PyTuple_New(2);
                    PyObject* r0 = PyLong_FromLongLong(col.rank);
                    if (k_tup && r0) {
                        Py_INCREF(tid);
                        PyTuple_SET_ITEM(k_tup, 0, tid);
                        PyTuple_SET_ITEM(k_tup, 1, r0);
                        raise_fail_not_found_ex("tensor_entries", k_tup, pos_key_str(pos) + " has no physical file", true);
                    } else {
                        Py_XDECREF(k_tup);
                        Py_XDECREF(r0);
                    }
                    Py_XDECREF(k_tup);
                }
                if (pos_owned) Py_DECREF(pos);
                Py_DECREF(order_o); Py_DECREF(isz_o);
                cleanup_cached_refs();
                Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                return nullptr;
            }
            auto it = by_identity.find(grp);
            if (it == by_identity.end()) {
                PyObject* rec = PyDict_GetItemWithError(paths, grp);
                if (!rec) {
                    if (!PyErr_Occurred()) {
                        PyObject* k_tup = PyTuple_New(2);
                        PyObject* r0 = PyLong_FromLongLong(col.rank);
                        if (k_tup && r0) {
                            Py_INCREF(tid);
                            PyTuple_SET_ITEM(k_tup, 0, tid);
                            PyTuple_SET_ITEM(k_tup, 1, r0);
                        } else {
                            Py_XDECREF(k_tup); Py_XDECREF(r0);
                            k_tup = Py_None; Py_INCREF(Py_None);
                        }
                        raise_fail_not_found_ex("file_paths", k_tup, pos_key_str(pos) + " list has no file path", true);
                        Py_DECREF(k_tup);
                    }
                    if (pos_owned) Py_DECREF(pos);
                    Py_DECREF(order_o); Py_DECREF(isz_o);
                    cleanup_cached_refs();
                    Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                    return nullptr;
                }
                PyObject* path_obj = PyTuple_GET_ITEM(rec, 0);
                PyObject* fp = PyTuple_GET_ITEM(rec, 1);
                if (fp == Py_None) {
                    bool leader_fb = false;
                    PyObject* leader = cpp_leader_pos_impl(grp, leader_fb);
                    if (leader_fb) {
                        leader = PyObject_CallFunctionObjArgs(leader_fn, grp, nullptr);
                    }
                    if (!leader) {
                        if (pos_owned) Py_DECREF(pos);
                        Py_DECREF(order_o); Py_DECREF(isz_o);
                        cleanup_cached_refs();
                        Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                        return nullptr;
                    }
                    PyObject* existing_fp = PyDict_GetItemWithError(files, path_obj);
                    if (existing_fp != nullptr) {
                        Py_INCREF(existing_fp);
                        fp = existing_fp;
                        PyObject* fp_ldr = PyObject_GetAttr(fp, G.k_leader);
                        int eq = fp_ldr ? PyObject_RichCompareBool(fp_ldr, leader, Py_EQ) : -1;
                        Py_XDECREF(fp_ldr);
                        Py_DECREF(leader);
                        if (eq != 1) {
                            if (eq >= 0) raise_fail_arg_ex("file_paths", "two physical lists use one path", true);
                            Py_DECREF(fp);
                            if (pos_owned) Py_DECREF(pos);
                            Py_DECREF(order_o); Py_DECREF(isz_o);
                            cleanup_cached_refs();
                            Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                            return nullptr;
                        }
                    } else {
                        if (PyErr_Occurred()) {
                            Py_DECREF(leader);
                            if (pos_owned) Py_DECREF(pos);
                            Py_DECREF(order_o); Py_DECREF(isz_o);
                            cleanup_cached_refs();
                            Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                            return nullptr;
                        }
                        fp = make_conn_file_raw(FileCls, path_obj, leader);
                        Py_DECREF(leader);
                        if (!fp || PyDict_SetItem(files, path_obj, fp) < 0) {
                            Py_XDECREF(fp);
                            if (pos_owned) Py_DECREF(pos);
                            Py_DECREF(order_o); Py_DECREF(isz_o);
                            cleanup_cached_refs();
                            Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                            return nullptr;
                        }
                    }
                    PyObject* new_rec = PyTuple_New(2);
                    if (!new_rec) {
                        Py_DECREF(fp);
                        if (pos_owned) Py_DECREF(pos);
                        Py_DECREF(order_o); Py_DECREF(isz_o);
                        cleanup_cached_refs();
                        Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                        return nullptr;
                    }
                    Py_INCREF(path_obj);
                    PyTuple_SET_ITEM(new_rec, 0, path_obj);
                    PyTuple_SET_ITEM(new_rec, 1, fp);  // steals fp
                    int rc_p = PyDict_SetItem(paths, grp, new_rec);
                    Py_DECREF(new_rec);
                    if (rc_p < 0) {
                        if (pos_owned) Py_DECREF(pos);
                        Py_DECREF(order_o); Py_DECREF(isz_o);
                        cleanup_cached_refs();
                        Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                        return nullptr;
                    }
                }
                PyObject* fs = PyObject_GetAttr(fp, G.k_slots);
                PyObject* fst = PyObject_GetAttr(fp, G.k_starts);
                if (!fs || !fst) {
                    Py_XDECREF(fs); Py_XDECREF(fst);
                    if (pos_owned) Py_DECREF(pos);
                    Py_DECREF(order_o); Py_DECREF(isz_o);
                    cleanup_cached_refs();
                    Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                    return nullptr;
                }
                it = by_identity.emplace(grp, CachedFileState{fp, path_obj, fs, fst, 0}).first;
                for (const auto& kv : by_identity) {
                    if (kv.first != grp && kv.second.fp == fp) {
                        it->second.size = kv.second.size;
                        break;
                    }
                }
            }
            CachedFileState& st = it->second;
            int64_t cur_off = st.size;
            PyObject* off_o = PyLong_FromLongLong(cur_off);
            PyObject* slot = off_o ? make_conn_slot_raw(SlotCls, pos, order_o, col.obj, isz_o, off_o) : nullptr;
            if (!slot) {
                Py_XDECREF(off_o);
                if (pos_owned) Py_DECREF(pos);
                Py_DECREF(order_o); Py_DECREF(isz_o);
                cleanup_cached_refs();
                Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                return nullptr;
            }
            int rc1 = PyList_Append(st.fp_slots, slot);
            int rc2 = PyList_Append(st.fp_starts, off_o);
            Py_DECREF(off_o);
            PyObject* slot_pair = PyTuple_New(2);
            if (rc1 < 0 || rc2 < 0 || !slot_pair) {
                Py_XDECREF(slot_pair); Py_DECREF(slot);
                if (pos_owned) Py_DECREF(pos);
                Py_DECREF(order_o); Py_DECREF(isz_o);
                cleanup_cached_refs();
                Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                return nullptr;
            }
            Py_INCREF(st.path_obj);
            PyTuple_SET_ITEM(slot_pair, 0, st.path_obj);
            PyTuple_SET_ITEM(slot_pair, 1, slot);  // steals slot
            int rc3 = PyDict_SetItem(slots, pos, slot_pair);
            Py_DECREF(slot_pair);
            if (pos_owned) Py_DECREF(pos);
            if (rc3 < 0) {
                Py_DECREF(order_o); Py_DECREF(isz_o);
                cleanup_cached_refs();
                Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
                return nullptr;
            }
            int64_t new_sz = cur_off + col.nbytes * isz;
            st.size = new_sz;
            // Sync if value-equal groups shared the same fp
            for (auto& kv : by_identity) {
                if (kv.second.fp == st.fp) kv.second.size = new_sz;
            }
        }
        Py_DECREF(order_o);
        Py_DECREF(isz_o);
    }

    // Write final fp.size once per FilePayload
    for (const auto& kv : by_identity) {
        PyObject* sz_o = PyLong_FromLongLong(kv.second.size);
        if (!sz_o || PyObject_SetAttr(kv.second.fp, G.k_size, sz_o) < 0) {
            Py_XDECREF(sz_o);
            cleanup_cached_refs();
            Py_DECREF(files); Py_DECREF(slots); Py_DECREF(paths); Py_DECREF(entries);
            return nullptr;
        }
        Py_DECREF(sz_o);
    }
    cleanup_cached_refs();
    Py_DECREF(paths);
    Py_DECREF(entries);

    PyObject* res = PyObject_CallFunctionObjArgs(IndexCls, files, slots, nullptr);
    Py_DECREF(files);
    Py_DECREF(slots);
    return res;
}

static PyObject* emit_pairs_from_ivs(PyObject* tid, int64_t isz, const std::vector<Interval>& iv,
                                       PyObject* path, int64_t cpo, int64_t sisz) {
    PyObject* out = PyList_New((Py_ssize_t)iv.size());
    if (!out) return nullptr;
    int64_t l_elems = 0;
    for (size_t i = 0; i < iv.size(); ++i) {
        int64_t a = iv[i].lo;
        int64_t b = iv[i].hi;
        int64_t elems = b - a;
        PyObject* off_c = PyLong_FromLongLong(a * isz);
        PyObject* sz_c = off_c ? PyLong_FromLongLong(elems * isz) : nullptr;
        PyObject* off_s = sz_c ? PyLong_FromLongLong(cpo + l_elems * sisz) : nullptr;
        PyObject* sz_s = off_s ? PyLong_FromLongLong(elems * sisz) : nullptr;
        PyObject* rc = sz_s ? make_range_compute_raw(tid, off_c, sz_c) : nullptr;
        PyObject* rs = rc ? make_range_storage_raw(path, off_s, sz_s) : nullptr;
        Py_XDECREF(off_c); Py_XDECREF(sz_c); Py_XDECREF(off_s); Py_XDECREF(sz_s);
        PyObject* tup = (rc && rs) ? PyTuple_New(2) : nullptr;
        if (!tup) {
            Py_XDECREF(rc); Py_XDECREF(rs);
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, 0, rc);
        PyTuple_SET_ITEM(tup, 1, rs);
        PyList_SET_ITEM(out, (Py_ssize_t)i, tup);
        l_elems += elems;
    }
    return out;
}

static PyObject* py_save_box_exact_pairs(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // args: (tid, itemsize, box_obj, path, cpo, slot_itemsize)
    if (nargs != 6) return nullptr;
    PyObject* tid = args[0];
    int64_t isz = 0, cpo = 0, sisz = 0;
    if (!as_int64_coerce(args[1], isz) || !as_int64_coerce(args[4], cpo) || !as_int64_coerce(args[5], sisz)) {
        PyErr_SetString(PyExc_TypeError, "sizes and offset must be int");
        return nullptr;
    }
    PyObject* sh_o = PyObject_GetAttr(args[2], G.k_shape);
    PyObject* lo_o = PyObject_GetAttr(args[2], G.k_lo);
    PyObject* hi_o = PyObject_GetAttr(args[2], G.k_hi);
    if (!sh_o || !lo_o || !hi_o) {
        Py_XDECREF(sh_o); Py_XDECREF(lo_o); Py_XDECREF(hi_o);
        return nullptr;
    }
    std::vector<int64_t> sh, lo, hi;
    bool ok = extract_int_seq(sh_o, "global_shape", sh, true) &&
              extract_int_seq(lo_o, "lo", lo, false) &&
              extract_int_seq(hi_o, "hi", hi, false);
    Py_DECREF(sh_o); Py_DECREF(lo_o); Py_DECREF(hi_o);
    if (!ok) return nullptr;
    std::vector<Interval> iv;
    cpp_box_to_intervals(sh, lo, hi, iv);
    return emit_pairs_from_ivs(tid, isz, iv, args[3], cpo, sisz);
}

static PyObject* py_save_exact_pairs(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // args: (tid, itemsize, iv_obj, path, cpo, slot_itemsize)
    if (nargs != 6) return nullptr;
    int64_t isz = 0, cpo = 0, sisz = 0;
    if (!as_int64_coerce(args[1], isz) || !as_int64_coerce(args[4], cpo) || !as_int64_coerce(args[5], sisz)) {
        PyErr_SetString(PyExc_TypeError, "sizes and offset must be int");
        return nullptr;
    }
    std::vector<Interval> iv;
    if (!read_intervals_from_obj(args[2], iv)) return nullptr;
    return emit_pairs_from_ivs(args[0], isz, iv, args[3], cpo, sisz);
}

// ---------------------------------------------------------------------------
// 11. Registry initialization (bind_types)
// ---------------------------------------------------------------------------

static void init_interned_keys() {
    if (G.initialized) return;
    G.k_tensor_id = intern("tensor_id");
    G.k_rank = intern("rank");
    G.k_global_tensor_id = intern("global_tensor_id");
    G.k_global_tensor_meta = intern("global_tensor_meta");
    G.k_global_shape = intern("global_shape");
    G.k_dtype = intern("dtype");
    G.k_itemsize = intern("itemsize");
    G.k_placements = intern("placements");
    G.k_mesh = intern("mesh");
    G.k_d_tensor = intern("d_tensor");
    G.k_underlying_d_tensor = intern("underlying_d_tensor");
    G.k_shape = intern("shape");
    G.k_named_d_tensors = intern("named_d_tensors");
    G.k_tensor_ids = intern("tensor_ids");
    G.k_tensor_entries = intern("tensor_entries");
    G.k_file_paths = intern("file_paths");
    G.k_container_format = intern("container_format");
    G.k_disjoint_storage_mesh_list = intern("disjoint_storage_mesh_list");
    G.k_tensor_slots = intern("tensor_slots");
    G.k_content_slots = intern("content_slots");
    G.k_underlying_mesh = intern("underlying_mesh");
    G.k_slices = intern("slices");
    G.k_start = intern("start");
    G.k_stop = intern("stop");
    G.k_step = intern("step");
    G.k_permutation = intern("permutation");
    G.k_size = intern("size");
    G.k_ranks = intern("ranks");
    G.k_max = intern("max");
    G.k_value = intern("value");
    G.k_axis = intern("axis");
    G.k_d_tensor_table = intern("d_tensor_table");
    G.k_data_accessor = intern("data_accessor");
    G.k_physical_layout = intern("physical_layout");
    G.k_begin_save = intern("begin_save");
    G.k_begin_load = intern("begin_load");
    G.k_check_constraints = intern("check_constraints");
    G.k_alias = intern("alias");
    G.k_msg = intern("msg");
    G.k_torch_d_tensor = intern("torch_d_tensor");
    G.k_lo = intern("lo");
    G.k_hi = intern("hi");
    G.k_box = intern("box");
    G.k_intervals_cache = intern("_intervals_cache");
    G.k_pos = intern("pos");
    G.k_tensor_order = intern("tensor_order");
    G.k_ownership = intern("ownership");
    G.k_contiguous_payload_offset = intern("contiguous_payload_offset");
    G.k_nbytes = intern("nbytes");
    G.k_global_tensor_offset = intern("global_tensor_offset");
    G.k_file_path = intern("file_path");
    G.k_leader = intern("leader");
    G.k_slots = intern("slots");
    G.k_starts = intern("starts");
    G.k_path = intern("path");
    G.k_payload_size_cache = intern("_payload_size_cache");
    G.initialized = true;
}

static PyObject* py_bind_types(PyObject* /*self*/, PyObject* dict) {
    if (!PyDict_Check(dict)) {
        PyErr_SetString(PyExc_TypeError, "bind_types expects a dict");
        return nullptr;
    }
    auto get_opt = [&](const char* key) -> PyObject* {
        PyObject* v = PyDict_GetItemString(dict, key);
        if (v == Py_None) return nullptr;
        if (v) Py_INCREF(v);  // keep module reference alive across reloads if any
        return v;
    };
    init_interned_keys();

    auto set_if = [&](PyObject*& dst, const char* key) {
        PyObject* v = get_opt(key);
        if (v) {
            Py_XDECREF(dst);
            dst = v;
        }
    };

    set_if(G.Box, "Box");
    set_if(G.ConstantOne, "ConstantOne");
    set_if(G.TensorCount, "TensorCount");
    set_if(G.WorldSize, "WorldSize");
    set_if(G.ArrangedMesh, "ArrangedMesh");
    set_if(G.LiteralMesh, "LiteralMesh");
    set_if(G.ReshapedMesh, "ReshapedMesh");
    set_if(G.PermutedMesh, "PermutedMesh");
    set_if(G.SlicedMesh, "SlicedMesh");
    set_if(G.Slice, "Slice");
    set_if(G.SlotOuterProductMesh, "SlotOuterProductMesh");
    set_if(G.DisjointStorageMeshList, "DisjointStorageMeshList");
    set_if(G.TensorComponentPos, "TensorComponentPos");
    set_if(G.PhysicalLayoutTable, "PhysicalLayoutTable");
    set_if(G.GlobalTensorMeta, "GlobalTensorMeta");
    set_if(G.NaiveDTensor, "NaiveDTensor");
    set_if(G.ReshapedDTensor, "ReshapedDTensor");
    set_if(G.NamedDTensor, "NamedDTensor");
    set_if(G.DTensorTable, "DTensorTable");
    set_if(G.Shard, "Shard");
    set_if(G.Replicate, "Replicate");
    set_if(G.Partial, "Partial");
    set_if(G.Ok, "Ok");
    set_if(G.Err, "Err");
    set_if(G.ComputeDTensorsView, "ComputeDTensorsView");
    set_if(G.StorageDTensorsView, "StorageDTensorsView");
    set_if(G.CacheDTensorsView, "CacheDTensorsView");
    set_if(G.RangeFromComputeView, "RangeFromComputeView");
    set_if(G.RangeFromStorageView, "RangeFromStorageView");
    set_if(G.DTensorsViewMapCore, "DTensorsViewMapCore");
    set_if(G.FailCls, "Fail");
    set_if(G.ConstraintViolationErrorCls, "ConstraintViolationError");
    set_if(G.InvalidArgumentErrorCls, "InvalidArgumentError");
    set_if(G.NotFoundErrorCls, "NotFoundError");
    set_if(G.BoxStridedCls, "BoxStrided");
    set_if(G.OwnershipCls, "Ownership");
    set_if(G.ConnFailCls, "ConnFail");
    set_if(G.ConnInvalidArgumentErrorCls, "ConnInvalidArgumentError");
    set_if(G.ConnNotFoundErrorCls, "ConnNotFoundError");
    set_if(G.np_ndarray, "np_ndarray");
    set_if(G.np_int64, "np_int64");
    set_if(G.empty_iv, "empty_iv");
    set_if(G.ok_none, "ok_none");

    PyObject* dc_map = PyDict_GetItemString(dict, "_dc_fields");
    if (dc_map && PyDict_Check(dc_map)) {
        PyObject *cls = nullptr, *fnames = nullptr;
        Py_ssize_t p = 0;
        while (PyDict_Next(dc_map, &p, &cls, &fnames)) {
            Py_INCREF(cls);
            G.data_types.insert(cls);
            std::vector<PyObject*> names;
            Py_ssize_t nf = PyTuple_GET_SIZE(fnames);
            for (Py_ssize_t i = 0; i < nf; ++i) {
                PyObject* s = PyTuple_GET_ITEM(fnames, i);
                Py_INCREF(s);
                PyUnicode_InternInPlace(&s);
                names.push_back(s);
            }
            G.dc_fields[cls] = std::move(names);
        }
    }

    PyObject* err_set = PyDict_GetItemString(dict, "_error_types");
    if (err_set && PyTuple_Check(err_set)) {
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(err_set); ++i) {
            PyObject* cls = PyTuple_GET_ITEM(err_set, i);
            Py_INCREF(cls);
            G.error_types.insert(cls);
            G.data_types.insert(cls);
        }
    }

    PyObject* hooks = PyDict_GetItemString(dict, "_extra_hooks");
    if (hooks && PyDict_Check(hooks)) {
        PyObject *cls = nullptr, *fn = nullptr;
        Py_ssize_t p = 0;
        while (PyDict_Next(hooks, &p, &cls, &fn)) {
            Py_INCREF(cls);
            Py_INCREF(fn);
            G.py_extra_hooks[cls] = fn;
        }
    }

    PyObject* defs = PyDict_GetItemString(dict, "_default_cc");
    if (defs && PyDict_Check(defs)) {
        PyObject *cls = nullptr, *fn = nullptr;
        Py_ssize_t p = 0;
        while (PyDict_Next(defs, &p, &cls, &fn)) {
            if (fn && fn != Py_None) {
                Py_INCREF(cls);
                Py_INCREF(fn);
                G.default_cc_fns[cls] = fn;
            }
        }
    }

    PyObject* tags_t = PyDict_GetItemString(dict, "_tag_types");
    if (tags_t && PyTuple_Check(tags_t)) {
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(tags_t); ++i) {
            PyObject* tcls = PyTuple_GET_ITEM(tags_t, i);
            Py_INCREF(tcls);
            G.tag_types.insert(tcls);
            G.installed_tp_hash[tcls] = ((PyTypeObject*)tcls)->tp_hash;
        }
    }

    // Install direct C tp_hash on hot immutable-hash key/leaf types (NOT DisjointStorageMeshList,
    // so test_setup_scaling.py's DisjointStorageMeshList.__hash__ monkeypatching runs unmodified!)
    if (G.TensorComponentPos) {
        PyTypeObject* tp = (PyTypeObject*)G.TensorComponentPos;
        tp->tp_hash = cpp_pos_tp_hash;
        PyType_Modified(tp);
        G.installed_tp_hash[G.TensorComponentPos] = cpp_pos_tp_hash;
    }
    PyObject* dc_hashed[] = {
        G.Slice, G.SlicedMesh, G.ArrangedMesh, G.LiteralMesh, G.ReshapedMesh,
        G.PermutedMesh, G.SlotOuterProductMesh, G.GlobalTensorMeta,
        G.Shard, G.Replicate, G.Partial, G.RangeFromComputeView, G.RangeFromStorageView,
    };
    for (PyObject* cls_o : dc_hashed) {
        if (cls_o) {
            PyTypeObject* tp = (PyTypeObject*)cls_o;
            tp->tp_hash = cpp_dc_tp_hash;
            PyType_Modified(tp);
            G.installed_tp_hash[cls_o] = cpp_dc_tp_hash;
        }
    }

    Py_RETURN_NONE;
}

static PyMethodDef Methods[] = {
    {"bind_types", py_bind_types, METH_O, "Bind Python data types and constructors"},
    {"fast_pos_hash", py_fast_pos_hash, METH_O, "Fast __hash__ for TensorComponentPos"},
    {"fast_field_hash", (PyCFunction)(void*)py_fast_field_hash, METH_FASTCALL, "Fast field_hash"},
    {"build_tensor_index", py_build_tensor_index, METH_O, "Build {tensor_id: order} dict"},
    {"tensor_ids_of", py_tensor_ids_of, METH_O, "Extract list of global_tensor_id strings"},
    {"table_order_of", (PyCFunction)(void*)py_table_order_of, METH_FASTCALL, "Validated O(1) table order lookup"},
    {"iv_total", py_iv_total, METH_O, "Sum interval lengths"},
    {"iv_normalize", py_iv_normalize, METH_O, "Normalize interval array"},
    {"iv_intersect", (PyCFunction)(void*)py_iv_intersect, METH_FASTCALL, "Intersect two interval arrays"},
    {"iv_subtract", (PyCFunction)(void*)py_iv_subtract, METH_FASTCALL, "Subtract interval arrays"},
    {"iv_prefix", (PyCFunction)(void*)py_iv_prefix, METH_FASTCALL, "Local offset prefix lookup"},
    {"box_to_intervals", (PyCFunction)(void*)py_box_to_intervals, METH_FASTCALL, "Convert box to row-major intervals"},
    {"storage_mesh_cells", py_storage_mesh_cells, METH_O, "Set of (t, w) cells for a StorageMesh"},
    {"storage_columns", py_storage_columns, METH_O, "Compute nonempty storage columns & disjointness"},
    {"owned_geometry_or_intervals", (PyCFunction)(void*)py_owned_geometry_or_intervals, METH_FASTCALL, "Fast owned Box or intervals"},
    {"is_designated_writer", (PyCFunction)(void*)py_is_designated_writer, METH_FASTCALL, "Fast designated writer check"},
    {"participants_of", (PyCFunction)(void*)py_participants_of, METH_FASTCALL, "Sorted participant ranks"},
    {"conn_nonempty_columns", py_conn_nonempty_columns, METH_O, "Fast gdtensor_conn nonempty_columns"},
    {"cells_to_rects", py_cells_to_rects, METH_O, "Coalesce sorted cells into disjoint rectangles"},
    {"cells_to_meshes", (PyCFunction)(void*)py_cells_to_meshes, METH_FASTCALL, "Coalesce sorted cells into SlicedMesh objects"},
    {"box_intersect", (PyCFunction)(void*)py_box_intersect, METH_FASTCALL, "Fast Box intersection"},
    {"leader_pos", py_leader_pos, METH_O, "Fast leader TensorComponentPos"},
    {"list_cells", py_list_cells, METH_O, "Sorted disjoint cells of DisjointStorageMeshList"},
    {"grouped_lists", py_grouped_lists, METH_O, "Group layout.tensor_entries by list identity & value"},
    {"unique_lists", (PyCFunction)(void*)py_unique_lists, METH_FASTCALL, "Unique leader -> list dict"},
    {"capture_snapshot", (PyCFunction)(void*)py_capture_snapshot, METH_FASTCALL, "Capture fast C++ MetadataSnapshot"},
    {"check_constraints", py_check_constraints, METH_O, "Fast C++ check_constraints traversal"},
    {"tensor_rows", py_tensor_rows, METH_O, "Fast DTensorTable -> {tid: (order, nd)}"},
    {"check_same_tensors", (PyCFunction)(void*)py_check_same_tensors, METH_FASTCALL, "Fast check_same_tensors validation"},
    {"build_payload_index", (PyCFunction)(void*)py_build_payload_index, METH_FASTCALL, "Fused C++ PayloadIndex builder"},
    {"conn_build_payload_index", (PyCFunction)(void*)py_conn_build_payload_index, METH_FASTCALL, "Fused C++ conn PayloadIndex builder"},
    {"save_box_exact_pairs", (PyCFunction)(void*)py_save_box_exact_pairs, METH_FASTCALL, "Emit exact save range pairs from Box"},
    {"save_exact_pairs", (PyCFunction)(void*)py_save_exact_pairs, METH_FASTCALL, "Emit exact save range pairs from intervals"},
    {nullptr, nullptr, 0, nullptr},
};

// Suppress unused warning if any helper kept for upcoming payload builder
[[maybe_unused]] static Py_ssize_t _unused_find_linear_ref() {
    return find_order_linear(nullptr, nullptr);
}

static struct PyModuleDef ModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_gdtensor_cpp",
    "C++17 accelerator for gdtensor control plane",
    -1,
    Methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__gdtensor_cpp(void) {
    init_interned_keys();
    if (PyType_Ready(&CppMetadataSnapshotType) < 0) return nullptr;
    PyObject* m = PyModule_Create(&ModuleDef);
    if (!m) return nullptr;
    Py_INCREF(&CppMetadataSnapshotType);
    if (PyModule_AddObject(m, "MetadataSnapshot", (PyObject*)&CppMetadataSnapshotType) < 0) {
        Py_DECREF(&CppMetadataSnapshotType);
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
