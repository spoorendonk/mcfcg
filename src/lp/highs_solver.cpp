#include <Highs.h>

#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

#include "mcfcg/lp/lp_solver.h"
#include "mcfcg/util/tolerances.h"

namespace mcfcg {

// Shared across every backend (declared in lp_solver.h, defined once here in the
// always-compiled HiGHS TU). One concise provenance line per solver
// construction — i.e. once per CG solve, since the loop builds one solver.
void log_solver_config(const char* backend, const char* version, const char* method, bool gpu,
                       int threads) {
    char threads_buf[32];
    if (gpu) {
        std::snprintf(threads_buf, sizeof(threads_buf), "n/a(GPU)");
    } else if (threads > 0) {
        std::snprintf(threads_buf, sizeof(threads_buf), "%d", threads);
    } else {
        std::snprintf(threads_buf, sizeof(threads_buf), "auto(%u)",
                      std::thread::hardware_concurrency());
    }
    std::fprintf(stderr,
                 "[lp-config] backend=%s version=%s method=%s exec=%s presolve=off crossover=off "
                 "tol=%g threads=%s\n",
                 backend, version, method, gpu ? "GPU" : "CPU", BARRIER_TOL, threads_buf);
}

namespace {

// Whether `value` is one whole number of the option's type. HiGHS' own parser
// is not enough: it compares variables sscanf never set when an integer has no
// digits ("-", ""), so it may accept it, and reads a double by atof, which
// takes "" as 0 and drops a junk suffix.
bool is_whole_number(HighsOptionType type, const std::string& value) {
    const char* text = value.c_str();
    char* end = nullptr;
    errno = 0;
    if (type == HighsOptionType::kInt) {
        const long long number = std::strtoll(text, &end, 10);
        return end != text && *end == '\0' && errno == 0 &&
               number >= std::numeric_limits<HighsInt>::min() &&
               number <= std::numeric_limits<HighsInt>::max();
    }
    const double number = std::strtod(text, &end);
    return end != text && *end == '\0' && (errno != ERANGE || !std::isinf(number));
}

HighsOptionCheck set_highs_option(Highs& highs, const std::string& name, const std::string& value) {
    HighsOptionType type{};
    if (highs.getOptionType(name, type) != HighsStatus::kOk) {
        return HighsOptionCheck::UnknownName;
    }
    // solve() sets it on every call, so a value given here would never run.
    if (name == "run_crossover") {
        return HighsOptionCheck::SetByMcfcg;
    }
    const bool numeric = type == HighsOptionType::kInt || type == HighsOptionType::kDouble;
    if ((numeric && !is_whole_number(type, value)) ||
        highs.setOptionValue(name, value) != HighsStatus::kOk) {
        return HighsOptionCheck::BadValue;
    }
    return HighsOptionCheck::Ok;
}

}  // namespace

class HiGHSSolver : public LPSolver {
private:
    Highs _highs;
    std::string _method;
    uint32_t _num_solves = 0;
    uint32_t _num_fallbacks = 0;
    uint32_t _num_cols = 0;
    uint32_t _num_rows = 0;

public:
    explicit HiGHSSolver(bool verbose, const HighsOptions& options) {
        _highs.setOptionValue("output_flag", verbose);
        // Pinned identically across all backends (presolve off, crossover off,
        // tol = BARRIER_TOL) so cross-solver timings compare like for like.
        // Crossover off yields a pure interior-point solution (no basis); the
        // column-aging path falls back to the COL_ACTIVE_EPS primal threshold.
        _highs.setOptionValue("presolve", "off");
        // Crossover off by default (pure interior-point, fast per CG iter); the
        // CG loop re-requests it via solve(certify=true) only when it stalls
        // with basic slacks. HiPO's interior solution is then non-vertex and
        // leaves the demand-row slacks at O(tol) > 0, which the path-CG
        // feasibility gate can't certify; crossover rounds it to a vertex
        // (slacks exactly 0) so a slack-free UB can be recorded. See README.
        _highs.setOptionValue("run_crossover", "off");
        _highs.setOptionValue("primal_feasibility_tolerance", BARRIER_TOL);
        _highs.setOptionValue("dual_feasibility_tolerance", BARRIER_TOL);
        // LP method: default to the HiPO interior-point solver. On these
        // column-generation masters HiPO is ~2x faster than HiGHS' simplex
        // default (grid15 tree: HiPO 70s vs simplex 148s) and matches the
        // MOSEK/COPT barrier objectives. Override via
        // MCFCG_HIGHS_SOLVER = simplex | ipx | hipo | pdlp.
        const char* highs_method = std::getenv("MCFCG_HIGHS_SOLVER");
        const char* method = highs_method != nullptr ? highs_method : "hipo";
        // Since v1.16 HiGHS rejects solver=hipo when HiPO's extras are not
        // linked (before, it fell back to dual simplex). Ignoring the status
        // would leave the solver at its default while the banner below still
        // reads method=hipo, so a rejected method is an error.
        _method = method;
        if (_highs.setOptionValue("solver", _method) != HighsStatus::kOk) {
            throw std::runtime_error(std::string("HiGHS rejected solver=") + method +
                                     " (for hipo: HiPO's extras are not linked, see "
                                     "BUILD_SHARED_EXTRAS_LIB in CMakeLists.txt; "
                                     "--verbose-solver shows HiGHS' reason)");
        }
        // The caller's options last, so they win over the settings above.
        std::string echoed;
        for (const auto& [name, value] : options) {
            const std::string setting = std::string(name).append("=").append(value);
            if (set_highs_option(_highs, name, value) != HighsOptionCheck::Ok) {
                throw std::invalid_argument("HiGHS option refused: " + setting);
            }
            echoed.append(" ").append(setting);
        }
        // A caller's solver=... replaces the method the banner and the HiPO
        // fallback go by.
        _highs.getOptionValue("solver", _method);
        // Settings that run another method than solver names (#73): since v1.16
        // solver=ipm runs HiPO, or IPX when HiPO's extras are not linked (then
        // solver=hipo is rejected; our CMake always links them). Under
        // run_centring every solver runs IPX, and a redo with simplex would too.
        bool run_centring = false;
        _highs.getOptionValue("run_centring", run_centring);
        if (run_centring) {
            _method = "ipx";
        } else if (_method == "ipm") {
            _method = _highs.setOptionValue("solver", "hipo") == HighsStatus::kOk ? "hipo" : "ipx";
        }
        HighsModel model;
        model.lp_.sense_ = ObjSense::kMinimize;
        model.lp_.offset_ = 0.0;
        _highs.passModel(std::move(model));
        HighsInt threads = 0;
        _highs.getOptionValue("threads", threads);
        log_solver_config("highs", highs_version().c_str(), _method.c_str(), /*gpu=*/false,
                          static_cast<int>(threads));
        if (!echoed.empty()) {
            std::fprintf(stderr, "[lp-options] backend=highs%s\n", echoed.c_str());
        }
    }

    HiGHSSolver(const HiGHSSolver&) = delete;
    HiGHSSolver& operator=(const HiGHSSolver&) = delete;
    HiGHSSolver(HiGHSSolver&&) = delete;
    HiGHSSolver& operator=(HiGHSSolver&&) = delete;

    ~HiGHSSolver() override {
        if (_num_fallbacks > 0) {
            std::fprintf(stderr, "[lp-fallback] backend=highs total=%u of %u solves\n",
                         _num_fallbacks, _num_solves);
        }
    }

    uint32_t add_cols(const std::vector<double>& obj, const std::vector<double>& lb,
                      const std::vector<double>& ub) override {
        uint32_t first = _num_cols;
        auto n = static_cast<HighsInt>(obj.size());
        _highs.addCols(n, obj.data(), lb.data(), ub.data(), 0, nullptr, nullptr, nullptr);
        _num_cols += static_cast<uint32_t>(n);
        return first;
    }

    uint32_t add_cols(const std::vector<double>& obj, const std::vector<double>& lb,
                      const std::vector<double>& ub, const std::vector<uint32_t>& starts,
                      const std::vector<uint32_t>& row_indices,
                      const std::vector<double>& values) override {
        assert(starts.size() == obj.size() + 1 && starts.back() == values.size() &&
               "add_cols requires starts.size() == n+1 with starts.back() == values.size()");
        uint32_t first = _num_cols;
        auto n = static_cast<HighsInt>(obj.size());
        auto nnz = static_cast<HighsInt>(values.size());

        // Convert uint32_t starts/indices to HighsInt
        std::vector<HighsInt> h_starts(starts.size());
        for (size_t i = 0; i < starts.size(); ++i) {
            h_starts[i] = static_cast<HighsInt>(starts[i]);
        }
        std::vector<HighsInt> h_indices(row_indices.size());
        for (size_t i = 0; i < row_indices.size(); ++i) {
            h_indices[i] = static_cast<HighsInt>(row_indices[i]);
        }

        _highs.addCols(n, obj.data(), lb.data(), ub.data(), nnz, h_starts.data(), h_indices.data(),
                       values.data());
        _num_cols += static_cast<uint32_t>(n);
        return first;
    }

    uint32_t add_rows(const std::vector<double>& lb, const std::vector<double>& ub,
                      const std::vector<uint32_t>& starts, const std::vector<uint32_t>& indices,
                      const std::vector<double>& values) override {
        assert(starts.size() == lb.size() + 1 && starts.back() == values.size() &&
               "add_rows requires starts.size() == m+1 with starts.back() == values.size()");
        uint32_t first = _num_rows;
        auto m = static_cast<HighsInt>(lb.size());
        auto nnz = static_cast<HighsInt>(values.size());

        std::vector<HighsInt> h_starts(starts.size());
        for (size_t i = 0; i < starts.size(); ++i) {
            h_starts[i] = static_cast<HighsInt>(starts[i]);
        }

        std::vector<HighsInt> h_indices(indices.size());
        for (size_t i = 0; i < indices.size(); ++i) {
            h_indices[i] = static_cast<HighsInt>(indices[i]);
        }

        _highs.addRows(m, lb.data(), ub.data(), nnz, h_starts.data(), h_indices.data(),
                       values.data());
        _num_rows += static_cast<uint32_t>(m);
        return first;
    }

    void delete_cols(std::vector<int32_t>& mask) override {
        std::vector<HighsInt> h_mask(mask.begin(), mask.end());
        _highs.deleteCols(h_mask.data());
        // HiGHS writes new indices into the mask: -1 for deleted, new index
        // otherwise
        uint32_t surviving = 0;
        for (size_t i = 0; i < h_mask.size(); ++i) {
            mask[i] = static_cast<int32_t>(h_mask[i]);
            if (mask[i] >= 0) {
                ++surviving;
            }
        }
        _num_cols = surviving;
    }

    void set_col_cost(uint32_t col, double cost) override {
        _highs.changeColCost(static_cast<HighsInt>(col), cost);
    }

    void delete_rows(std::vector<int32_t>& mask) override {
        std::vector<HighsInt> h_mask(mask.begin(), mask.end());
        _highs.deleteRows(h_mask.data());
        uint32_t surviving = 0;
        for (size_t i = 0; i < h_mask.size(); ++i) {
            mask[i] = static_cast<int32_t>(h_mask[i]);
            if (mask[i] >= 0) {
                ++surviving;
            }
        }
        _num_rows = surviving;
    }

    [[nodiscard]] bool certify_runs_crossover() const override { return true; }

    LPStatus solve(bool certify) override {
        // Crossover is requested only on a certify solve (the CG loop's stall
        // recovery): round the interior point to a vertex so basic slacks
        // collapse to exactly 0 and a slack-free UB can be certified.
        _highs.setOptionValue("run_crossover", certify ? "on" : "off");
        ++_num_solves;
        auto status = _highs.run();
        // HiPO can end a feasible LP in an internal error, e.g. a NaN when its
        // gap is already about 1.2e-8 to 2.5e-8 against a target of 1e-8
        // (#63, BUS-7896 under load). Solving the same LP again with HiPO, as
        // the certify retry in solve_cg does, repeats the trajectory digit for
        // digit and fails the same way, so this one LP is solved by simplex
        // instead. HiGHS does that itself for an Unknown HiPO status (with
        // crossover on, so only on a certify solve, and without a line here),
        // but not for an error. Any other error of HiPO's is redone too, e.g.
        // "infeasible or unbounded", which simplex settles. The line is printed without
        // --verbose-solver too: benchmark_solvers.py counts it, since the run's
        // time is then not HiPO's alone.
        if (status == HighsStatus::kError && _method == "hipo") {
            ++_num_fallbacks;
            std::fprintf(stderr,
                         "[lp-fallback] backend=highs solve=%u: hipo failed (%s), redone with "
                         "simplex\n",
                         _num_solves, _highs.modelStatusToString(_highs.getModelStatus()).c_str());
            _highs.setOptionValue("solver", "simplex");
            status = _highs.run();
            _highs.setOptionValue("solver", _method);
        }
        if (status != HighsStatus::kOk) {
            return LPStatus::Error;
        }
        auto model_status = _highs.getModelStatus();
        switch (model_status) {
            case HighsModelStatus::kOptimal:
                return LPStatus::Optimal;
            case HighsModelStatus::kInfeasible:
                return LPStatus::Infeasible;
            case HighsModelStatus::kUnbounded:
                return LPStatus::Unbounded;
            default:
                return LPStatus::Error;
        }
    }

    [[nodiscard]] double get_obj() const override {
        double val = 0.0;
        _highs.getInfoValue("objective_function_value", val);
        return val;
    }

    [[nodiscard]] std::vector<double> get_primals() const override {
        const auto& sol = _highs.getSolution();
        return sol.col_value;
    }

    [[nodiscard]] std::vector<double> get_duals() const override {
        const auto& sol = _highs.getSolution();
        return sol.row_dual;
    }

    [[nodiscard]] std::vector<double> get_reduced_costs() const override {
        const auto& sol = _highs.getSolution();
        return sol.col_dual;
    }

    [[nodiscard]] uint32_t num_cols() const override { return _num_cols; }
    [[nodiscard]] uint32_t num_rows() const override { return _num_rows; }

    [[nodiscard]] bool has_basis() const override { return _highs.getBasis().valid; }

    [[nodiscard]] std::vector<bool> get_basic_cols() const override {
        const auto& basis = _highs.getBasis();
        std::vector<bool> result(basis.col_status.size());
        for (size_t i = 0; i < basis.col_status.size(); ++i) {
            result[i] = (basis.col_status[i] == HighsBasisStatus::kBasic);
        }
        return result;
    }
};

// Githash identifies the upstream tag. Builds before v1.16.0 carried a local
// HiPO patch the hash cannot show; PROVENANCE.txt section 4.
std::string highs_version() { return std::string(highsVersion()) + "-" + highsGithash(); }

std::unique_ptr<LPSolver> create_lp_solver(bool verbose, const HighsOptions& options) {
    return std::make_unique<HiGHSSolver>(verbose, options);
}

HighsOptionCheck check_highs_option(const std::string& name, const std::string& value) {
    Highs scratch;
    // Before any query: an unknown name or a bad value is otherwise logged on
    // stdout, which carries the CLI's result row.
    scratch.setOptionValue("output_flag", false);
    return set_highs_option(scratch, name, value);
}

}  // namespace mcfcg
