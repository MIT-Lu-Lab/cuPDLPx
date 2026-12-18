/*
Copyright 2025 Haihao Lu

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "cupdlpx.h"
#include "mps_parser.h"

namespace py = pybind11;

// keepalive for numpy arrays
struct MatrixKeepalive
{
    // keep every owner to prolong lifetime
    std::vector<py::object> owners;
    // temporary storage for index downcast
    std::vector<int32_t> tmp_rowptr, tmp_colind;
    std::vector<int32_t> tmp_row, tmp_col;
};

// view of matrix with keepalive
struct PyMatrixView
{
    matrix_desc_t desc{};
    MatrixKeepalive keep;
};

// get contiguous double numpy array
static py::array get_array_f64_c_contig(py::object obj, const char *name)
{
    // nullptr if obj is None
    if (!obj || obj.is_none())
    {
        throw std::invalid_argument(std::string(name) + " is None.");
    }
    // cast to numpy array
    py::array arr = py::cast<py::array>(obj);
    // must have at least 1 dim
    if (arr.ndim() <= 0)
    {
        throw std::invalid_argument(std::string(name) + " must be array.");
    }
    // make contiguous double array
    py::array_t<double, py::array::c_style | py::array::forcecast> out(arr);
    return py::reinterpret_borrow<py::array>(out);
}

// get double pointer to contiguous 1D numpy array
static const double *get_arr_ptr_f64_or_null(py::object obj, const char *name, MatrixKeepalive &keep)
{
    // nullptr if obj is None
    if (!obj || obj.is_none())
    {
        return nullptr;
    }
    // cast to numpy array
    py::array arr = py::cast<py::array>(obj);
    // must have at least 1 dim
    if (arr.ndim() != 1)
    {
        throw std::invalid_argument(std::string(name) + " must be 1D.");
    }
    // make contiguous double array
    py::array_t<double, py::array::c_style | py::array::forcecast> out(arr);
    // keep alive the array owning the memory
    keep.owners.push_back(out);
    // return pointer
    return out.data();
}

// get int32 pointer to contiguous numpy array
static const int32_t *
get_index_ptr_i32(py::object obj, const char *name, MatrixKeepalive &keep, std::vector<int32_t> &tmp_vec)
{
    // nullptr if obj is None
    if (!obj || obj.is_none())
    {
        throw std::invalid_argument(std::string(name) + " is None.");
    }
    // cast to numpy array
    py::array arr = py::cast<py::array>(obj);
    // must have at least 1 dim
    if (arr.ndim() != 1)
    {
        throw std::invalid_argument(std::string(name) + " must be 1D.");
    }
    // make int32 array
    const auto dt = py::dtype(arr.dtype());
    constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();
    // contiguous int32 array
    if (dt.equal(py::dtype::of<int32_t>()))
    {
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> out(arr);
        keep.owners.push_back(out);
        return out.data();
    }
    // int64 -> int32 with range check
    if (dt.equal(py::dtype::of<int64_t>()))
    {
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> a(arr);
        const int64_t *p = a.data();
        const py::ssize_t n = a.size();
        tmp_vec.resize(static_cast<size_t>(n));
        for (py::ssize_t i = 0; i < n; ++i)
        {
            int64_t v = p[i];
            if (v < 0 || v > I32_MAX)
            {
                throw std::overflow_error(std::string(name) +
                                          " has value out of int32 range; "
                                          "backend currently supports only 32-bit indices.");
            }
            tmp_vec[static_cast<size_t>(i)] = static_cast<int32_t>(v);
        }
        return tmp_vec.data();
    }
    // unsupported dtype
    throw std::invalid_argument(std::string(name) + " must be int32 or int64.");
}

// helper function to convert norm string to enum
static norm_type_t parse_norm_string(const std::string &s)
{
    std::string lower = s;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

    if (lower == "l2")
    {
        return NORM_TYPE_L2;
    }
    else if (lower == "linf")
    {
        return NORM_TYPE_L_INF;
    }
    else
    {
        throw std::invalid_argument("Unknown norm type: " + s + ". Use 'l2' or 'linf'.");
    }
}

// ensure 1D array or None with expected length
static void ensure_len_or_null(py::object obj, const char *name, int expect_len)
{
    // nullptr if obj is None
    if (!obj || obj.is_none())
    {
        return;
    }
    // cast to numpy array
    py::array arr = py::cast<py::array>(obj);
    // must have at least 1 dim
    if (arr.ndim() != 1)
    {
        throw std::invalid_argument(std::string(name) + " must be 1D.");
    }
    // check length
    if ((int)arr.size() != expect_len)
    {
        throw std::invalid_argument(std::string(name) + " length mismatch: expect " + std::to_string(expect_len) +
                                    ", got " + std::to_string((int)arr.size()));
    }
}

// convert termination reason to string
static const char *status_to_str(termination_reason_t r)
{
    switch (r)
    {
        case TERMINATION_REASON_OPTIMAL:
            return "OPTIMAL";
        case TERMINATION_REASON_PRIMAL_INFEASIBLE:
            return "PRIMAL_INFEASIBLE";
        case TERMINATION_REASON_DUAL_INFEASIBLE:
            return "DUAL_INFEASIBLE";
        case TERMINATION_REASON_INFEASIBLE_OR_UNBOUNDED:
            return "INFEASIBLE_OR_UNBOUNDED";
        case TERMINATION_REASON_TIME_LIMIT:
            return "TIME_LIMIT";
        case TERMINATION_REASON_ITERATION_LIMIT:
            return "ITERATION_LIMIT";
        case TERMINATION_REASON_FEAS_POLISH_SUCCESS:
            return "FEAS_POLISH_SUCCESS";
        case TERMINATION_REASON_UNSPECIFIED:
            return "UNSPECIFIED";
        default:
            return "UNKNOWN";
    }
}

// convert termination reason to int code
static int status_to_code(termination_reason_t r)
{
    switch (r)
    {
        case TERMINATION_REASON_OPTIMAL:
            return 0;
        case TERMINATION_REASON_PRIMAL_INFEASIBLE:
            return 1;
        case TERMINATION_REASON_DUAL_INFEASIBLE:
            return 2;
        case TERMINATION_REASON_TIME_LIMIT:
            return 3;
        case TERMINATION_REASON_ITERATION_LIMIT:
            return 4;
        case TERMINATION_REASON_INFEASIBLE_OR_UNBOUNDED:
            return 5;
        case TERMINATION_REASON_FEAS_POLISH_SUCCESS:
            return 6;
        case TERMINATION_REASON_UNSPECIFIED:
        default:
            return -1;
    }
}

static void validate_result_dimensions(const cupdlpx_result_t *res, int expected_n, int expected_m)
{
    if (res->num_variables != expected_n || res->num_constraints != expected_m)
    {
        throw std::runtime_error("solve_lp_problem returned result dimensions " + std::to_string(res->num_variables) +
                                 "x" + std::to_string(res->num_constraints) + ", expected " +
                                 std::to_string(expected_n) + "x" + std::to_string(expected_m) + ".");
    }
    if (expected_n > 0 && !res->primal_solution)
    {
        throw std::runtime_error("solve_lp_problem returned NULL primal_solution.");
    }
    if (expected_m > 0 && !res->dual_solution)
    {
        throw std::runtime_error("solve_lp_problem returned NULL dual_solution.");
    }
    if (expected_n > 0 && !res->reduced_cost)
    {
        throw std::runtime_error("solve_lp_problem returned NULL reduced_cost.");
    }
}

// get default parameters as Python dict
static py::dict get_default_params_py()
{
    pdhg_parameters_t p;
    set_default_parameters(&p);
    py::dict d;

    // verbosity
    d["verbose"] = p.verbose;
    d["debug"] = p.debug;
    d["termination_evaluation_frequency"] = p.termination_evaluation_frequency;

    // tolerances
    d["eps_optimal_relative"] = p.termination_criteria.eps_optimal_relative;
    d["eps_feasible_relative"] = p.termination_criteria.eps_feasible_relative;
    d["eps_infeasible_relative"] = p.termination_criteria.eps_infeasible_relative;
    d["infeasible_ray_objective_margin"] = p.termination_criteria.infeasible_ray_objective_margin;

    // limits
    d["time_sec_limit"] = p.termination_criteria.time_sec_limit;
    d["iteration_limit"] = p.termination_criteria.iteration_limit;

    // rescaling
    d["geometric_mean_iterations"] = p.geometric_mean_iterations;
    d["l_inf_ruiz_iterations"] = p.l_inf_ruiz_iterations;
    d["has_pock_chambolle_alpha"] = p.has_pock_chambolle_alpha;
    d["pock_chambolle_alpha"] = p.pock_chambolle_alpha;
    d["bound_objective_rescaling"] = p.bound_objective_rescaling;

    // restart
    d["artificial_restart_threshold"] = p.restart_params.artificial_restart_threshold;
    d["sufficient_reduction_for_restart"] = p.restart_params.sufficient_reduction_for_restart;
    d["necessary_reduction_for_restart"] = p.restart_params.necessary_reduction_for_restart;
    d["k_p"] = p.restart_params.k_p;

    // reflection
    d["reflection_coefficient"] = p.reflection_coefficient;

    // feasiblity polishing
    d["feasibility_polishing"] = p.feasibility_polishing;
    d["infeasibility_detection"] = p.infeasibility_detection;
    d["eps_feas_polish_relative"] = p.termination_criteria.eps_feas_polish_relative;

    // Termination criteria norm
    d["optimality_norm"] = (p.optimality_norm == NORM_TYPE_L_INF) ? "linf" : "l2";
    // power method for singular value estimation
    d["sv_max_iter"] = p.sv_max_iter;
    d["sv_tol"] = p.sv_tol;

    // presolve
    d["presolve"] = p.presolve;

    d["matrix_zero_tol"] = p.matrix_zero_tol;
    d["infinite_bound"] = p.infinite_bound;

    // active-set step boost
    d["active_set_boost"] = p.active_set_boost;
    d["asb_activation_tol"] = p.asb_activation_tol;
    d["asb_window_iter"] = p.asb_window_iter;
    d["asb_safety_factor"] = p.asb_safety_factor;
    d["asb_max_reverts"] = p.asb_max_reverts;
    d["asb_min_raise_ratio"] = p.asb_min_raise_ratio;
    d["asb_reestimate_change_ratio"] = p.asb_reestimate_change_ratio;
    d["asb_constraint_tol"] = p.asb_constraint_tol;
    d["asb_variable_tol"] = p.asb_variable_tol;
    d["asb_divergence_ceiling_ratio"] = p.asb_divergence_ceiling_ratio;
    d["asb_divergence_margin"] = p.asb_divergence_margin;

    return d;
}

// parse parameters from Python dict
static void parse_params_from_python(py::object params_obj, pdhg_parameters_t *p)
{
    if (!params_obj || params_obj.is_none())
        return;
    py::dict d = params_obj.cast<py::dict>();

    // every key the readers below look at; anything else in the dict is a typo
    std::unordered_set<std::string> known_keys;

    auto getf = [&](const char *k, double &tgt)
    {
        known_keys.insert(k);
        if (d.contains(k))
        {
            py::object val = d[k];
            if (py::isinstance<py::bool_>(val))
            {
                throw std::invalid_argument(std::string(k) + " must be a number.");
            }
            try
            {
                tgt = py::cast<double>(val);
            }
            catch (const py::cast_error &)
            {
                throw std::invalid_argument(std::string(k) + " must be a number.");
            }
            if (!std::isfinite(tgt))
            {
                throw std::invalid_argument(std::string(k) + " must be finite.");
            }
        }
    };
    auto geti = [&](const char *k, int &tgt)
    {
        known_keys.insert(k);
        if (d.contains(k))
        {
            py::object val = d[k];
            if (py::isinstance<py::bool_>(val) || !py::isinstance<py::int_>(val))
            {
                throw std::invalid_argument(std::string(k) + " must be an int.");
            }
            try
            {
                tgt = py::cast<int>(val);
            }
            catch (const py::cast_error &)
            {
                throw std::invalid_argument(std::string(k) + " must fit in an int32.");
            }
        }
    };
    auto getb = [&](const char *k, bool &tgt)
    {
        known_keys.insert(k);
        if (d.contains(k))
        {
            py::object val = d[k];
            if (!py::isinstance<py::bool_>(val))
            {
                throw std::invalid_argument(std::string(k) + " must be a bool.");
            }
            tgt = py::cast<bool>(val);
        }
    };
    auto get_norm = [&](const char *k, norm_type_t &tgt)
    {
        known_keys.insert(k);
        if (d.contains(k))
        {
            py::object val = d[k];
            if (py::isinstance<py::str>(val))
            {
                std::string sval = py::cast<std::string>(val);
                tgt = parse_norm_string(sval);
            }
            else
            {
                throw std::invalid_argument("optimality_norm must be a string ('l2'/'linf')");
            }
        }
    };

    // verbosity
    getb("verbose", p->verbose);
    getb("debug", p->debug);
    geti("termination_evaluation_frequency", p->termination_evaluation_frequency);

    // tolerances
    getf("eps_optimal_relative", p->termination_criteria.eps_optimal_relative);
    getf("eps_feasible_relative", p->termination_criteria.eps_feasible_relative);
    getf("eps_infeasible_relative", p->termination_criteria.eps_infeasible_relative);
    getf("infeasible_ray_objective_margin", p->termination_criteria.infeasible_ray_objective_margin);

    // limits
    getf("time_sec_limit", p->termination_criteria.time_sec_limit);
    geti("iteration_limit", p->termination_criteria.iteration_limit);

    // rescaling
    geti("geometric_mean_iterations", p->geometric_mean_iterations);
    geti("l_inf_ruiz_iterations", p->l_inf_ruiz_iterations);
    getb("has_pock_chambolle_alpha", p->has_pock_chambolle_alpha);
    getf("pock_chambolle_alpha", p->pock_chambolle_alpha);
    getb("bound_objective_rescaling", p->bound_objective_rescaling);

    // restart
    getf("artificial_restart_threshold", p->restart_params.artificial_restart_threshold);
    getf("sufficient_reduction_for_restart", p->restart_params.sufficient_reduction_for_restart);
    getf("necessary_reduction_for_restart", p->restart_params.necessary_reduction_for_restart);
    getf("k_p", p->restart_params.k_p);

    // reflection
    getf("reflection_coefficient", p->reflection_coefficient);

    // Feasibility Polishing
    getb("feasibility_polishing", p->feasibility_polishing);
    getb("infeasibility_detection", p->infeasibility_detection);
    getf("eps_feas_polish_relative", p->termination_criteria.eps_feas_polish_relative);

    // Termination criteria norm
    get_norm("optimality_norm", p->optimality_norm);
    // power method for singular value estimation
    geti("sv_max_iter", p->sv_max_iter);
    getf("sv_tol", p->sv_tol);

    // presolve
    getb("presolve", p->presolve);

    getf("matrix_zero_tol", p->matrix_zero_tol);
    getf("infinite_bound", p->infinite_bound);

    // active-set step boost
    getb("active_set_boost", p->active_set_boost);
    getf("asb_activation_tol", p->asb_activation_tol);
    geti("asb_window_iter", p->asb_window_iter);
    getf("asb_safety_factor", p->asb_safety_factor);
    geti("asb_max_reverts", p->asb_max_reverts);
    getf("asb_min_raise_ratio", p->asb_min_raise_ratio);
    getf("asb_reestimate_change_ratio", p->asb_reestimate_change_ratio);
    getf("asb_constraint_tol", p->asb_constraint_tol);
    getf("asb_variable_tol", p->asb_variable_tol);
    getf("asb_divergence_ceiling_ratio", p->asb_divergence_ceiling_ratio);
    getf("asb_divergence_margin", p->asb_divergence_margin);

    for (auto item : d)
    {
        std::string key = py::str(item.first);
        if (!known_keys.count(key))
        {
            throw std::invalid_argument("Unknown parameter '" + key + "'.");
        }
    }

    char validation_error[256];
    if (cupdlpx_validate_parameters(p, validation_error, sizeof(validation_error)) != 0)
    {
        throw std::invalid_argument(validation_error);
    }
}

// throw if a 1D array's length differs from the expected value
static void expect_len(py::object obj, py::ssize_t expected, const char *name)
{
    py::array arr = py::cast<py::array>(obj);
    if (arr.ndim() != 1)
    {
        throw std::invalid_argument(std::string(name) + " must be 1D.");
    }
    if (arr.size() != expected)
    {
        throw std::invalid_argument(std::string(name) + " has wrong length: expected " + std::to_string(expected) +
                                    ", got " + std::to_string((long long)arr.size()));
    }
}

static void validate_finite_array(const double *data, py::ssize_t size, const char *name)
{
    if (!data)
    {
        return;
    }
    for (py::ssize_t i = 0; i < size; ++i)
    {
        if (!std::isfinite(data[i]))
        {
            throw std::invalid_argument(std::string(name) + " must contain only finite values.");
        }
    }
}

static void validate_no_nan_array(const double *data, py::ssize_t size, const char *name)
{
    if (!data)
    {
        return;
    }
    for (py::ssize_t i = 0; i < size; ++i)
    {
        if (std::isnan(data[i]))
        {
            throw std::invalid_argument(std::string(name) + " must not contain NaN.");
        }
    }
}

static void validate_bounds(const double *lower, const double *upper, int size, const char *name)
{
    if (!lower || !upper)
    {
        return;
    }
    for (int i = 0; i < size; ++i)
    {
        if (lower[i] > upper[i])
        {
            throw std::invalid_argument(std::string(name) + ": lower bounds must be <= upper bounds.");
        }
    }
}

// validate a compressed (CSR/CSC) index structure
static void
validate_compressed(const int32_t *indptr, const int32_t *indices, int major, int minor, int nnz, const char *fmt)
{
    if (indptr[0] != 0)
    {
        throw std::invalid_argument(std::string(fmt) + ".indptr[0] must be 0.");
    }
    for (int i = 0; i < major; ++i)
    {
        if (indptr[i] > indptr[i + 1])
        {
            throw std::invalid_argument(std::string(fmt) + ".indptr must be non-decreasing.");
        }
    }
    if (indptr[major] != nnz)
    {
        throw std::invalid_argument(std::string(fmt) + ".indptr[-1] must equal nnz.");
    }
    for (int k = 0; k < nnz; ++k)
    {
        if (indices[k] < 0 || indices[k] >= minor)
        {
            throw std::invalid_argument(std::string(fmt) + " has an index out of range [0, dim).");
        }
    }
}

// validate COO row/column indices are within [0, m) and [0, n) respectively
static void validate_coo(const int32_t *row, const int32_t *col, int m, int n, int nnz)
{
    for (int k = 0; k < nnz; ++k)
    {
        if (row[k] < 0 || row[k] >= m)
        {
            throw std::invalid_argument("coo.row has an index out of range [0, m).");
        }
        if (col[k] < 0 || col[k] >= n)
        {
            throw std::invalid_argument("coo.col has an index out of range [0, n).");
        }
    }
}

// view of matrix from Python
static PyMatrixView get_matrix_from_python(py::object A)
{
    // initialize output
    PyMatrixView out;
    auto &desc = out.desc;
    // get shape
    if (!py::hasattr(A, "shape"))
    {
        throw std::invalid_argument("matrix A must be numpy.ndarray or scipy.sparse matrix (no .shape attr)");
    }
    auto shape = A.attr("shape").cast<py::tuple>();
    if (shape.size() != 2)
    {
        throw std::invalid_argument("matrix A must be 2D");
    }
    desc.m = shape[0].cast<int>();
    desc.n = shape[1].cast<int>();

    // numpy ndarray as dense matrix
    if (py::isinstance<py::array>(A))
    {
        py::array d = get_array_f64_c_contig(A, "dense matrix (float64)"); // get contiguous data array
        auto req = d.request();
        if (req.ndim != 2)
        {
            throw std::invalid_argument("dense matrix must be 2D");
        }
        validate_finite_array(static_cast<const double *>(req.ptr), d.size(), "dense matrix");
        desc.m = static_cast<int>(req.shape[0]);
        desc.n = static_cast<int>(req.shape[1]);
        desc.fmt = matrix_dense;
        desc.data.dense.A = static_cast<const double *>(req.ptr);
        out.keep.owners.push_back(d); // keep alive
        return out;
    }

    // SciPy sparse
    std::string fmt = "unknown";
    if (py::hasattr(A, "format"))
        fmt = py::str(A.attr("format"));
    // CSR
    if (fmt == "csr")
    {
        py::object rp = A.attr("indptr");
        py::object ci = A.attr("indices");
        py::object vv = A.attr("data");
        py::array v64 = get_array_f64_c_contig(vv, "csr.data(float64)"); // get contiguous data array
        validate_finite_array(static_cast<const double *>(v64.request().ptr), v64.size(), "csr.data");
        desc.fmt = matrix_csr;
        desc.data.csr.nnz = static_cast<int>(v64.size());
        // check index array lengths before dereferencing
        expect_len(rp, static_cast<py::ssize_t>(desc.m) + 1, "csr.indptr");
        expect_len(ci, static_cast<py::ssize_t>(desc.data.csr.nnz), "csr.indices");
        desc.data.csr.row_ptr = get_index_ptr_i32(rp, "csr.indptr", out.keep, out.keep.tmp_rowptr);
        desc.data.csr.col_ind = get_index_ptr_i32(ci, "csr.indices", out.keep, out.keep.tmp_colind);
        desc.data.csr.vals = static_cast<const double *>(v64.request().ptr);
        // validate structure (protects the public solve_once entry)
        validate_compressed(desc.data.csr.row_ptr, desc.data.csr.col_ind, desc.m, desc.n, desc.data.csr.nnz, "csr");
        out.keep.owners.push_back(v64); // keep alive
        return out;
    }
    // CSC
    if (fmt == "csc")
    {
        py::object cp = A.attr("indptr");
        py::object ri = A.attr("indices");
        py::object vv = A.attr("data");
        py::array v64 = get_array_f64_c_contig(vv, "csc.data(float64)"); // get contiguous data array
        validate_finite_array(static_cast<const double *>(v64.request().ptr), v64.size(), "csc.data");
        desc.fmt = matrix_csc;
        desc.data.csc.nnz = static_cast<int>(v64.size());
        // check index array lengths before dereferencing
        expect_len(cp, static_cast<py::ssize_t>(desc.n) + 1, "csc.indptr");
        expect_len(ri, static_cast<py::ssize_t>(desc.data.csc.nnz), "csc.indices");
        desc.data.csc.col_ptr = get_index_ptr_i32(cp, "csc.indptr", out.keep, out.keep.tmp_rowptr);
        desc.data.csc.row_ind = get_index_ptr_i32(ri, "csc.indices", out.keep, out.keep.tmp_colind);
        desc.data.csc.vals = static_cast<const double *>(v64.request().ptr);
        // validate structure (major=n, minor=m for CSC)
        validate_compressed(desc.data.csc.col_ptr, desc.data.csc.row_ind, desc.n, desc.m, desc.data.csc.nnz, "csc");
        out.keep.owners.push_back(v64); // keep alive
        return out;
    }
    // COO
    if (fmt == "coo")
    {
        py::object rr = A.attr("row");
        py::object cc = A.attr("col");
        py::object vv = A.attr("data");
        py::array v64 = get_array_f64_c_contig(vv, "coo.data(float64)"); // get contiguous data array
        validate_finite_array(static_cast<const double *>(v64.request().ptr), v64.size(), "coo.data");
        desc.fmt = matrix_coo;
        desc.data.coo.nnz = static_cast<int>(v64.size());
        // check index array lengths before dereferencing
        expect_len(rr, static_cast<py::ssize_t>(desc.data.coo.nnz), "coo.row");
        expect_len(cc, static_cast<py::ssize_t>(desc.data.coo.nnz), "coo.col");
        desc.data.coo.row_ind = get_index_ptr_i32(rr, "coo.row", out.keep, out.keep.tmp_row);
        desc.data.coo.col_ind = get_index_ptr_i32(cc, "coo.col", out.keep, out.keep.tmp_col);
        desc.data.coo.vals = static_cast<const double *>(v64.request().ptr);
        // validate indices are within [0, m) x [0, n)
        validate_coo(desc.data.coo.row_ind, desc.data.coo.col_ind, desc.m, desc.n, desc.data.coo.nnz);
        out.keep.owners.push_back(v64); // keep alive
        return out;
    }

    // unsupported format
    throw std::invalid_argument("Unsupported matrix A: expected numpy.ndarray or scipy.sparse (csr/csc/coo)");
}

// solve function
static py::dict solve_once(py::object A,
                           py::object objective_vector,          // c
                           py::object objective_constant,        // c0 (optional → 0)
                           py::object variable_lower_bound,      // lb (optional → -inf)
                           py::object variable_upper_bound,      // ub (optional → inf)
                           py::object constraint_lower_bound,    // l  (optional → -inf)
                           py::object constraint_upper_bound,    // u  (optional → inf)
                           py::object params = py::none(),       // PDHG parameters (optional → default)
                           py::object primal_start = py::none(), // warm start primal solution (optional)
                           py::object dual_start = py::none(),   // warm start dual solution (optional)
                           bool minimize = true                  // objective sense (true → minimize)
)
{
    // parse matrix
    PyMatrixView view = get_matrix_from_python(A);
    const int m = view.desc.m;
    const int n = view.desc.n;
    // get vector pointers
    ensure_len_or_null(objective_vector, "objective_vector", n);
    ensure_len_or_null(variable_lower_bound, "variable_lower_bound", n);
    ensure_len_or_null(variable_upper_bound, "variable_upper_bound", n);
    ensure_len_or_null(constraint_lower_bound, "constraint_lower_bound", m);
    ensure_len_or_null(constraint_upper_bound, "constraint_upper_bound", m);
    const double *c_ptr = get_arr_ptr_f64_or_null(objective_vector, "objective_vector", view.keep);
    const double *lb_ptr = get_arr_ptr_f64_or_null(variable_lower_bound, "variable_lower_bound", view.keep);
    const double *ub_ptr = get_arr_ptr_f64_or_null(variable_upper_bound, "variable_upper_bound", view.keep);
    const double *l_ptr = get_arr_ptr_f64_or_null(constraint_lower_bound, "constraint_lower_bound", view.keep);
    const double *u_ptr = get_arr_ptr_f64_or_null(constraint_upper_bound, "constraint_upper_bound", view.keep);
    validate_finite_array(c_ptr, n, "objective_vector");
    validate_no_nan_array(lb_ptr, n, "variable_lower_bound");
    validate_no_nan_array(ub_ptr, n, "variable_upper_bound");
    validate_no_nan_array(l_ptr, m, "constraint_lower_bound");
    validate_no_nan_array(u_ptr, m, "constraint_upper_bound");
    validate_bounds(lb_ptr, ub_ptr, n, "variable bounds");
    validate_bounds(l_ptr, u_ptr, m, "constraint bounds");
    // get objective constant
    double c0_local = 0.0;
    double *c0_ptr = nullptr;
    if (objective_constant && !objective_constant.is_none())
    {
        c0_local = py::cast<double>(objective_constant);
        if (!std::isfinite(c0_local))
        {
            throw std::invalid_argument("objective_constant must be finite.");
        }
        c0_ptr = &c0_local;
    }

    // build problem
    objective_sense_t sense = minimize ? OBJECTIVE_SENSE_MINIMIZE : OBJECTIVE_SENSE_MAXIMIZE;
    lp_problem_t *prob = create_lp_problem(c_ptr,      // objective vector
                                           &view.desc, // constraint matrix
                                           l_ptr,      // constraint lower bound
                                           u_ptr,      // constraint upper bound
                                           lb_ptr,     // variable lower bound
                                           ub_ptr,     // variable upper bound
                                           c0_ptr,     // objective constant
                                           &sense      // objective sense
    );
    if (!prob)
    {
        throw std::runtime_error("create_lp_problem failed.");
    }
    // free the problem even if a conversion/validation below throws
    std::unique_ptr<lp_problem_t, decltype(&lp_problem_free)> prob_guard(prob, &lp_problem_free);

    // set warm start values if provided
    if ((primal_start && !primal_start.is_none()) || (dual_start && !dual_start.is_none()))
    {
        // validate dimensions and get pointers
        ensure_len_or_null(primal_start, "primal_start", n);
        ensure_len_or_null(dual_start, "dual_start", m);
        const double *primal_ptr = get_arr_ptr_f64_or_null(primal_start, "primal_start", view.keep);
        const double *dual_ptr = get_arr_ptr_f64_or_null(dual_start, "dual_start", view.keep);
        validate_finite_array(primal_ptr, n, "primal_start");
        validate_finite_array(dual_ptr, m, "dual_start");

        set_start_values(prob, primal_ptr, dual_ptr);
    }

    // parse PDHG params
    pdhg_parameters_t local_params;
    set_default_parameters(&local_params);
    parse_params_from_python(params, &local_params);
    // solve (release GIL during compute)
    cupdlpx_result_t *res = nullptr;
    {
        py::gil_scoped_release release;
        res = solve_lp_problem(prob, &local_params);
    }
    // problem is no longer needed once the solve returns
    prob_guard.reset();
    if (!res)
    {
        throw std::runtime_error("solve_lp_problem returned NULL.");
    }
    // free the result even if a conversion below throws
    std::unique_ptr<cupdlpx_result_t, decltype(&cupdlpx_result_free)> res_guard(res, &cupdlpx_result_free);

    // parse result
    validate_result_dimensions(res, n, m);
    const int n_out = res->num_variables;
    const int m_out = res->num_constraints;
    py::array_t<double> x({n_out});
    py::array_t<double> y({m_out});
    py::array_t<double> rc({n_out});
    {
        auto xb = x.request(), yb = y.request(), rcb = rc.request();
        if (n_out > 0)
        {
            std::memcpy(xb.ptr, res->primal_solution, sizeof(double) * n_out);
            std::memcpy(rcb.ptr, res->reduced_cost, sizeof(double) * n_out);
        }
        if (m_out > 0)
        {
            std::memcpy(yb.ptr, res->dual_solution, sizeof(double) * m_out);
        }
    }
    // build info dict
    py::dict info;
    // solution
    info["X"] = x;
    info["Pi"] = y;
    info["RC"] = rc;
    // objectives and gaps
    info["PrimalObj"] = res->primal_objective_value;
    info["DualObj"] = res->dual_objective_value;
    info["ObjectiveGap"] = res->objective_gap;
    info["RelativeObjectiveGap"] = res->relative_objective_gap;
    // stats
    info["Status"] = py::str(status_to_str(res->termination_reason));
    info["StatusCode"] = status_to_code(res->termination_reason);
    info["Iterations"] = res->total_count;
    info["RescalingTimeSec"] = res->rescaling_time_sec;
    info["RuntimeSec"] = res->cumulative_time_sec;
    // residuals
    info["RelativePrimalResidual"] = res->relative_primal_residual;
    info["RelativeDualResidual"] = res->relative_dual_residual;
    // rays
    info["MaxPrimalRayInfeas"] = res->max_primal_ray_infeasibility;
    info["MaxDualRayInfeas"] = res->max_dual_ray_infeasibility;
    info["PrimalRayLinObj"] = res->primal_ray_linear_objective;
    info["DualRayObj"] = res->dual_ray_objective;

    // active-set step boost statistics
    info["ASBRaiseCount"] = res->asb_raise_count;
    info["ASBRevertCount"] = res->asb_revert_count;
    info["ASBPowerIterations"] = res->asb_pi_iterations;

    // res freed by res_guard on return
    return info;
}

// read an MPS file into problem data arrays
static py::dict read_mps_py(const std::string &filename)
{
    lp_problem_t *prob = nullptr;
    {
        // release GIL during file parsing
        py::gil_scoped_release release;
        cupdlpx_gpu_init_async();
        prob = read_mps_file(filename.c_str());
    }
    if (!prob)
    {
        throw std::runtime_error("Failed to read MPS file: " + filename);
    }
    // free the problem even if a conversion below throws
    std::unique_ptr<lp_problem_t, decltype(&lp_problem_free)> guard(prob, &lp_problem_free);

    const int n = prob->num_variables;
    const int m = prob->num_constraints;
    const int nnz = prob->constraint_matrix_num_nonzeros;

    auto copy_f64 = [](const double *src, int len)
    {
        py::array_t<double> out({len});
        if (src && len > 0)
        {
            std::memcpy(out.request().ptr, src, sizeof(double) * static_cast<size_t>(len));
        }
        return out;
    };
    auto copy_i32 = [](const int *src, int len)
    {
        py::array_t<int32_t> out({len});
        if (src && len > 0)
        {
            std::memcpy(out.request().ptr, src, sizeof(int32_t) * static_cast<size_t>(len));
        }
        return out;
    };

    py::dict d;
    d["num_variables"] = n;
    d["num_constraints"] = m;
    d["objective_vector"] = copy_f64(prob->objective_vector, n);
    d["objective_constant"] = prob->objective_constant;
    d["maximize"] = (prob->objective_sense == OBJECTIVE_SENSE_MAXIMIZE);
    d["row_ptr"] = copy_i32(prob->constraint_matrix_row_pointers, m + 1);
    d["col_ind"] = copy_i32(prob->constraint_matrix_col_indices, nnz);
    d["values"] = copy_f64(prob->constraint_matrix_values, nnz);
    d["constraint_lower_bound"] = copy_f64(prob->constraint_lower_bound, m);
    d["constraint_upper_bound"] = copy_f64(prob->constraint_upper_bound, m);
    d["variable_lower_bound"] = copy_f64(prob->variable_lower_bound, n);
    d["variable_upper_bound"] = copy_f64(prob->variable_upper_bound, n);

    return d;
}

// module
// Validate a params dict the way solve_once will: defaults overlaid with the dict,
// then cupdlpx_validate_parameters. Raises ValueError on the first violation.
static void validate_params_py(py::object params_obj)
{
    pdhg_parameters_t p;
    set_default_parameters(&p);
    parse_params_from_python(params_obj, &p);
}

PYBIND11_MODULE(_cupdlpx_core, m)
{
    m.doc() = "cupdlpx core bindings (auto-detect dense/CSR/CSC/COO; initialize default params here)";

    // Python runs its atexit handlers before the C ones, so the CUDA
    // libraries are still intact while this waits.
    py::module_::import("atexit").attr("register")(
        py::cpp_function(&cupdlpx_gpu_init_wait, py::call_guard<py::gil_scoped_release>()));

    m.def("get_default_params", &get_default_params_py, "Return default PDHG parameters as a dict");

    m.def("validate_params",
          &validate_params_py,
          py::arg("params"),
          "Validate a params dict against the solver's parameter rules; raises ValueError");

    m.def("read_mps",
          &read_mps_py,
          py::arg("filename"),
          "Read an MPS file (optionally gzip-compressed) and return the LP data as a dict");

    m.def("solve_once",
          &solve_once,
          py::arg("A"),
          py::arg("objective_vector"),
          py::arg("objective_constant") = py::none(),
          py::arg("variable_lower_bound") = py::none(),
          py::arg("variable_upper_bound") = py::none(),
          py::arg("constraint_lower_bound") = py::none(),
          py::arg("constraint_upper_bound") = py::none(),
          py::arg("params") = py::none(),
          py::arg("primal_start") = py::none(),
          py::arg("dual_start") = py::none(),
          py::arg("minimize") = true);
}
