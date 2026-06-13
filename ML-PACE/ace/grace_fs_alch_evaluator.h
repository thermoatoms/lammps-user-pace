//
// Alchemical (continuous-species) variant of the GRACE/FS evaluator.
//
// Atoms whose species is one of the alchemical pair (mu_A, mu_B) carry a
// per-atom weight w in [0, 1] (read from the `lambda` array): the atom is
// a (1-w) : w mix of A : B. Species enters GRACE/FS at exactly two points,
// and both are mixed linearly BEFORE the FS nonlinearity:
//
//   neighbour side:  fr(n,l) *= Z(mu_j, n)
//                    ->  Z_eff(n) = (1-w_j) Z(A, n) + w_j Z(B, n)
//   central side:    rho_p = sum_func B * gen_cgs * coeff[mu_i]
//                    ->  coeff_eff = (1-w_i) coeff[A] + w_i coeff[B]
//                    and E0_eff   = (1-w_i) E0[A]    + w_i E0[B]
//
// At w = 0 / w = 1 this reduces EXACTLY to the discrete evaluator (one-hot
// mixing), which is the endpoint guarantee required for free-energy work.
// Validated against the TensorFlow model in validation/probe (P0.1) and
// against stock grace/fs (M2 tests).
//
// This class is a copy of GRACEFSBEvaluator (grace_fs_evaluator.h) with
// the two mixing sites added and the extrapolation/active-set/timer
// machinery removed for legibility. Basis-set classes are reused as-is.
//
// NOTE (ignored for now, by design): hard-core repulsion is absent in
// GRACE/FS (same as stock); only one alchemical pair per simulation.
//

#ifndef GRACE_FS_ALCH_EVALUATOR_H
#define GRACE_FS_ALCH_EVALUATOR_H

#include "ace/grace_fs_evaluator.h"

class GRACEFSAlchEvaluator {
public:
    // ---- alchemical state, set by the pair style ----
    SPECIES_TYPE mu_A = -1;            // internal species index of endpoint A
    SPECIES_TYPE mu_B = -1;            // internal species index of endpoint B
    const DOUBLE_TYPE *lambda = nullptr;  // per-atom w_B, indexed like x/type
                                          // (locals + ghosts); set every step

    // verify basis[mu_A] and basis[mu_B] share an identical function list
    // (ranks, ns, ls, ms, gen_cgs) — only coeff may differ. Exported GRACE
    // models satisfy this by construction; we assert rather than handle.
    void set_alchemical_pair(SPECIES_TYPE a, SPECIES_TYPE b);

    // w_B of an atom: its lambda if it belongs to the alchemical pair,
    // -1 to signal "discrete atom, use its own species".
    inline DOUBLE_TYPE alch_wB(SPECIES_TYPE mu, int atom_idx) const {
        if (lambda && (mu == mu_A || mu == mu_B)) return lambda[atom_idx];
        return -1.0;
    }

    // ---- lambda-gradient output (M3), filled by compute_atom ----
    // dE_i/dlambda_i through the central channel (mixed coeff + mixed E0)
    DOUBLE_TYPE dedlam_central = 0;
    // dE_i/dlambda_j for each neighbour slot jj (0 for discrete neighbours);
    // the pair style scatters these onto atoms and reverse-communicates
    Array1D<DOUBLE_TYPE> dedlam_neighbours = Array1D<DOUBLE_TYPE>("dedlam_neighbours");

    // ---- everything below mirrors GRACEFSBEvaluator ----
    Array3DLM<DOUBLE_TYPE> A = Array3DLM<DOUBLE_TYPE>("A");
    Array1D<DOUBLE_TYPE> rhos = Array1D<DOUBLE_TYPE>("rhos");
    Array1D<DOUBLE_TYPE> dF_drho = Array1D<DOUBLE_TYPE>("dF_drho");
    Array1D<DOUBLE_TYPE> rho_delta = Array1D<DOUBLE_TYPE>("rho_delta");  // ALCHEMY: d rhos/d lambda_i

    Array1D<int> element_type_mapping = Array1D<int>("element_type_mapping");

    DOUBLE_TYPE e_atom = 0;

    void compute_atom(int i, DOUBLE_TYPE **x, const SPECIES_TYPE *type, const int jnum,
                      const int *jlist);

    void resize_neighbours_cache(int max_jnum);

    Array3DLM<DOUBLE_TYPE> weights = Array3DLM<DOUBLE_TYPE>("weights");

    Array2D<DOUBLE_TYPE> DG_cache = Array2D<DOUBLE_TYPE>("DG_cache");
    Array3D<DOUBLE_TYPE> R_cache = Array3D<DOUBLE_TYPE>("R_cache");
    Array3D<DOUBLE_TYPE> DR_cache = Array3D<DOUBLE_TYPE>("DR_cache");
    Array3DLM<DOUBLE_TYPE> Y_cache = Array3DLM<DOUBLE_TYPE>("Y_cache");
    Array3DLM<ACEDRealYcomponent> DY_cache = Array3DLM<ACEDRealYcomponent>("dY_dense_cache");

    Array1D<DOUBLE_TYPE> dB_flatten = Array1D<DOUBLE_TYPE>("dB_flatten");
    Array1D<DOUBLE_TYPE> r_norms = Array1D<DOUBLE_TYPE>("r_norms");
    Array1D<DOUBLE_TYPE> inv_r_norms = Array1D<DOUBLE_TYPE>("inv_r_norms");
    Array2D<DOUBLE_TYPE> rhats = Array2D<DOUBLE_TYPE>("rhats");
    Array1D<SPECIES_TYPE> elements = Array1D<SPECIES_TYPE>("elements");
    Array1D<int> atom_indices = Array1D<int>("atom_indices");  // ALCHEMY: to read lambda[j]

    // ALCHEMY: per-neighbour effective chemical embedding, shape [max_jnum][nradmax]
    Array2D<DOUBLE_TYPE> Zeff_cache = Array2D<DOUBLE_TYPE>("Zeff_cache");
    // ALCHEMY: raw radial values fr(n,l)*nnorm (no Z), for the lambda-gradient
    Array3D<DOUBLE_TYPE> Rraw_cache = Array3D<DOUBLE_TYPE>("Rraw_cache");

    GRACEFSBasisSet basis_set;

    Array2D<DOUBLE_TYPE> neighbours_forces = Array2D<DOUBLE_TYPE>("neighbours_forces");

    void init(GRACEFSBasisSet &basis_set);
    void set_basis(GRACEFSBasisSet &basis_set);
};

#endif    //GRACE_FS_ALCH_EVALUATOR_H
