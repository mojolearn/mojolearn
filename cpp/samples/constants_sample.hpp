// SAMPLE, WRITTEN BY HAND (lane A-CPP): an excerpt of what the C++ template is meant to write into
// cpp/include/mojolearn/constants.hpp from capi/mojolearn_api.json's "constants" (the struct detail::Constant and the
// other modules are left out): a float, a string, a list of strings, a dict of ints, and one tree (a list of pairs
// holding None). Not compiled, not included.

namespace mojolearn {
namespace detail {

inline constexpr Constant constant_1[] = {::mojolearn::detail::Constant::none(), ::mojolearn::detail::Constant::integer(0LL)};
inline constexpr Constant constant_2[] = {::mojolearn::detail::Constant::text("bias"), ::mojolearn::detail::Constant::integer(1LL)};
inline constexpr Constant constant_3[] = {::mojolearn::detail::Constant::text("bias_residual"), ::mojolearn::detail::Constant::integer(2LL)};
inline constexpr Constant constant_4[] = {::mojolearn::detail::Constant::text("bias_silu"), ::mojolearn::detail::Constant::integer(3LL)};
inline constexpr Constant constant_5[] = {::mojolearn::detail::Constant::text("bias_gelu"), ::mojolearn::detail::Constant::integer(4LL)};
inline constexpr Constant constant_6[] = {::mojolearn::detail::Constant::list(::mojolearn::detail::constant_1, 2), ::mojolearn::detail::Constant::list(::mojolearn::detail::constant_2, 2), ::mojolearn::detail::Constant::list(::mojolearn::detail::constant_3, 2), ::mojolearn::detail::Constant::list(::mojolearn::detail::constant_4, 2), ::mojolearn::detail::Constant::list(::mojolearn::detail::constant_5, 2)};

} // namespace detail

namespace chem {
/// The columns of molecular_descriptors, in order (RDKit's descriptor names).
inline constexpr std::array<std::string_view, 12> DESCRIPTOR_NAMES = {{"MolWt", "HeavyAtomMolWt", "HeavyAtomCount", "NumHeteroatoms", "RingCount", "NumHDonors", "NumHAcceptors", "NHOHCount", "NOCount", "NumRotatableBonds", "TPSA", "NumValenceElectrons"}};
} // namespace chem

namespace astro {
/// The Earth's gravitational parameter (m^3 / s^2, EGM96 / WGS-84).
inline constexpr double GM_EARTH = 398600441800000.0;
/// The Earth's second zonal harmonic (EGM96, unnormalised).
inline constexpr double J2_EARTH = 0.00108262668;
/// The WGS-84 equatorial radius (m).
inline constexpr double R_EARTH = 6378137.0;
/// The Earth's rotation rate (rad / s, WGS-84).
inline constexpr double OMEGA_EARTH = 7.292115e-05;
} // namespace astro

namespace resample {
/// Statistic names accepted by bootstrap and permutation_test, with their integer codes.
inline constexpr std::array<std::pair<std::string_view, std::int64_t>, 6> STATISTICS = {{{"mean", 0LL}, {"std", 1LL}, {"quantile", 2LL}, {"pearson", 3LL}, {"diff_means", 4LL}, {"trimmed_mean", 5LL}}};
} // namespace resample

namespace linalg_fast {
/// The fused GEMM epilogues and their codes (None: no epilogue).
inline constexpr ::mojolearn::detail::Constant EPILOGUES = ::mojolearn::detail::Constant::list(::mojolearn::detail::constant_6, 5);
} // namespace linalg_fast

namespace models {
namespace config {
/// The absolute-position ceiling; a longer request is refused.
inline constexpr std::int64_t POSITION_CEILING = 8192LL;
} // namespace config
} // namespace models

} // namespace mojolearn
