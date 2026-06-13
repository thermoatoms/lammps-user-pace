//
// Alchemical GRACE/FS evaluator — see header for the math and contract.
// compute_atom follows grace_fs_evaluator.cpp line-for-line; the changes
// are marked with ALCHEMY comments.
//

#include "ace/grace_fs_alch_evaluator.h"

#include <stdexcept>

void GRACEFSAlchEvaluator::set_basis(GRACEFSBasisSet &bas) {
    this->basis_set = bas;
    init(this->basis_set);
}

void GRACEFSAlchEvaluator::init(GRACEFSBasisSet &bas) {
    // dimensions mirror GRACEFSBEvaluator::init exactly
    A.init(bas.nradmax + 1, bas.lmax + 1, "A");
    rhos.init(bas.ndensitymax, "rhos");
    dF_drho.init(bas.ndensitymax, "dF_drho");
    rho_delta.init(bas.ndensitymax, "rho_delta");    // ALCHEMY
    weights.init(bas.nradmax + 1, bas.lmax + 1, "weights");

    DG_cache.init(1, bas.nradbase, "DG_cache");
    DG_cache.fill(0);
    R_cache.init(1, bas.nradmax, bas.lmax + 1, "R_cache");
    R_cache.fill(0);
    DR_cache.init(1, bas.nradmax, bas.lmax + 1, "DR_cache");
    DR_cache.fill(0);
    Y_cache.init(1, bas.lmax + 1, "Y_cache");
    Y_cache.fill(0);
    DY_cache.init(1, bas.lmax + 1, "dY_dense_cache");
    DY_cache.fill({0., 0, 0});

    dB_flatten.init(bas.max_dB_array_size, "dB_flatten");
}

void GRACEFSAlchEvaluator::resize_neighbours_cache(int max_jnum) {
    // dimensions mirror GRACEFSBEvaluator::resize_neighbours_cache exactly
    if (r_norms.get_dim(0) < max_jnum) {
        R_cache.resize(max_jnum, basis_set.nradmax, basis_set.lmax + 1);
        R_cache.fill(0);
        DR_cache.resize(max_jnum, basis_set.nradmax, basis_set.lmax + 1);
        DR_cache.fill(0);
        DG_cache.resize(max_jnum, basis_set.nradbase);
        DG_cache.fill(0);
        Y_cache.resize(max_jnum, basis_set.lmax + 1);
        Y_cache.fill(0);
        DY_cache.resize(max_jnum, basis_set.lmax + 1);
        DY_cache.fill({0, 0, 0});

        r_norms.resize(max_jnum);
        inv_r_norms.resize(max_jnum);
        rhats.resize(max_jnum, 3);
        elements.resize(max_jnum);
        atom_indices.resize(max_jnum);                      // ALCHEMY
        Zeff_cache.resize(max_jnum, basis_set.nradmax);     // ALCHEMY
        Zeff_cache.fill(0);
        Rraw_cache.resize(max_jnum, basis_set.nradmax, basis_set.lmax + 1);  // ALCHEMY
        Rraw_cache.fill(0);
    }
}

void GRACEFSAlchEvaluator::set_alchemical_pair(SPECIES_TYPE a, SPECIES_TYPE b) {
    mu_A = a;
    mu_B = b;

    // the central-side mix assumes A and B expand over the SAME function
    // list (only coeff differs). True for models exported from GRACE,
    // where the function list comes from one tensor — assert, don't handle.
    auto same_size = [](const auto &x, const auto &y) {
        return x.get_size() == y.get_size();
    };
    auto identical = [&](const auto &x, const auto &y) {
        if (!same_size(x, y)) return false;
        for (size_t k = 0; k < x.get_size(); k++)
            if (x.get_data(k) != y.get_data(k)) return false;
        return true;
    };
    bool ok = identical(basis_set.ranks_flatten[mu_A], basis_set.ranks_flatten[mu_B]) &&
              identical(basis_set.ns_flatten[mu_A], basis_set.ns_flatten[mu_B]) &&
              identical(basis_set.ls_flatten[mu_A], basis_set.ls_flatten[mu_B]) &&
              identical(basis_set.ms_combs_flatten[mu_A], basis_set.ms_combs_flatten[mu_B]) &&
              identical(basis_set.gen_cgs_flatten[mu_A], basis_set.gen_cgs_flatten[mu_B]) &&
              same_size(basis_set.coeff_flatten[mu_A], basis_set.coeff_flatten[mu_B]);
    if (!ok)
        throw std::runtime_error(
            "grace/fs/alch: basis functions of the alchemical pair differ structurally");
}

void GRACEFSAlchEvaluator::compute_atom(int i, DOUBLE_TYPE **x, const SPECIES_TYPE *type,
                                        const int jnum, const int *jlist) {
    DOUBLE_TYPE evdwl = 0;
    DOUBLE_TYPE r_norm;
    DOUBLE_TYPE xn, yn, zn, r_xyz;
    DOUBLE_TYPE R, R_over_r, DR;
    DOUBLE_TYPE *r_hat;

    SPECIES_TYPE mu_j;
    RANK_TYPE r, rank, t;
    NS_TYPE n;
    LS_TYPE l;
    MS_TYPE m, m_t;

    NS_TYPE ns;
    LS_TYPE *ls;
    MS_TYPE *ms;

    int j, jj, func_ind, ms_ind;

    DOUBLE_TYPE Y, Y_DR;
    DOUBLE_TYPE B;
    DOUBLE_TYPE dB;
    Array1D<DOUBLE_TYPE> A_cache(basis_set.rankmax);
    ACEDRealYcomponent grad_phi_nlm, DY;

    Array1D<DOUBLE_TYPE> A_forward_prod(basis_set.rankmax + 1);
    Array1D<DOUBLE_TYPE> A_backward_prod(basis_set.rankmax + 1);

    DOUBLE_TYPE inv_r_norm;
    const DOUBLE_TYPE xtmp = x[i][0];
    const DOUBLE_TYPE ytmp = x[i][1];
    const DOUBLE_TYPE ztmp = x[i][2];
    DOUBLE_TYPE f_ji[3];

    bool is_element_mapping = element_type_mapping.get_size() > 0;
    SPECIES_TYPE mu_i;
    if (is_element_mapping)
        mu_i = element_type_mapping(type[i]);
    else
        mu_i = type[i];

    // ALCHEMY: central-atom mixing weight; w_i < 0 means discrete atom
    const DOUBLE_TYPE w_i = alch_wB(mu_i, i);
    const bool alch_central = (w_i >= 0);
    // for a mixed central atom the function list of mu_A is used (asserted
    // identical to mu_B's in set_alchemical_pair); coeff is mixed below
    const SPECIES_TYPE mu_basis = alch_central ? mu_A : mu_i;

    const SHORT_INT_TYPE total_basis_size = basis_set.basis[mu_basis].size();

    const DENSITY_TYPE ndensity = basis_set.embedding_specifications.ndensity;

    A.fill(0);
    rhos.fill(0);
    dF_drho.fill(0);
    neighbours_forces.resize(jnum, 3);
    neighbours_forces.fill(0.0);
    weights.fill(0);

    // ALCHEMY: lambda-gradient accumulators
    rho_delta.fill(0);
    dedlam_central = 0;
    dedlam_neighbours.resize(jnum);
    dedlam_neighbours.fill(0.0);

    const auto &ylm = basis_set.spherical_harmonics.real_ylm;
    const auto &dylm = basis_set.spherical_harmonics.real_dylm;

    const auto &fr = basis_set.radial_functions.fr;
    const auto &dfr = basis_set.radial_functions.dfr;
    const auto &Z = basis_set.radial_functions.Z;

    const auto &ranks_flatten = basis_set.ranks_flatten[mu_basis];
    const auto &ns_flatten = basis_set.ns_flatten[mu_basis];
    auto &ls_flatten = basis_set.ls_flatten[mu_basis];
    const auto &func_ind_to_ls = basis_set.func_ind_to_ls[mu_basis];
    const auto &num_ms_combs_flatten = basis_set.num_ms_combs_flatten[mu_basis];
    const auto &func_ind_to_ms_combs = basis_set.func_ind_to_ms_combs[mu_basis];
    auto &ms_combs_flatten = basis_set.ms_combs_flatten[mu_basis];
    const auto &func_ind_to_gen_cgs = basis_set.func_ind_to_gen_cgs[mu_basis];
    const auto &func_ind_to_coeff = basis_set.func_ind_to_coeff[mu_basis];
    const auto &gen_cgs_flatten = basis_set.gen_cgs_flatten[mu_basis];
    const auto &coeff_flatten = basis_set.coeff_flatten[mu_basis];

    // ALCHEMY: mixed readout coefficients of the central atom,
    // coeff_eff = (1 - w_i) * coeff[A] + w_i * coeff[B]
    const auto &coeff_A = basis_set.coeff_flatten[mu_A >= 0 ? mu_A : mu_basis];
    const auto &coeff_B = basis_set.coeff_flatten[mu_B >= 0 ? mu_B : mu_basis];
    auto coeff_eff = [&](size_t ind) -> DOUBLE_TYPE {
        if (alch_central) return (1.0 - w_i) * coeff_A.get_data(ind) + w_i * coeff_B.get_data(ind);
        return coeff_flatten.get_data(ind);
    };

    int jj_actual = 0;
    SPECIES_TYPE type_j = 0;
    Array1D<int> neighbour_index_mapping(jnum);
    //loop over neighbours, compute distance, consider only atoms within with r<cutoff
    for (jj = 0; jj < jnum; ++jj) {

        j = jlist[jj];
        xn = x[j][0] - xtmp;
        yn = x[j][1] - ytmp;
        zn = x[j][2] - ztmp;
        type_j = type[j];
        if (is_element_mapping)
            mu_j = element_type_mapping(type_j);
        else
            mu_j = type_j;

        r_xyz = sqrt(xn * xn + yn * yn + zn * zn);

        if (r_xyz >= basis_set.cutoffmax)
            continue;

        inv_r_norm = 1 / r_xyz;

        r_norms(jj_actual) = r_xyz;
        inv_r_norms(jj_actual) = inv_r_norm;
        rhats(jj_actual, 0) = xn * inv_r_norm;
        rhats(jj_actual, 1) = yn * inv_r_norm;
        rhats(jj_actual, 2) = zn * inv_r_norm;
        elements(jj_actual) = mu_j;
        atom_indices(jj_actual) = j;    // ALCHEMY
        neighbour_index_mapping(jj_actual) = jj;
        jj_actual++;
    }

    int jnum_actual = jj_actual;

    //ALGORITHM 1: Atomic base A
    for (jj = 0; jj < jnum_actual; ++jj) {
        r_norm = r_norms(jj);
        mu_j = elements(jj);
        r_hat = &rhats(jj, 0);

        //proxies
        auto &Y_jj = Y_cache(jj);
        auto &DY_jj = DY_cache(jj);

        // ALCHEMY: effective chemical embedding of neighbour j,
        // Z_eff(n) = (1 - w_j) * Z(A, n) + w_j * Z(B, n); discrete -> Z(mu_j, n)
        const DOUBLE_TYPE w_j = alch_wB(mu_j, atom_indices(jj));
        for (n = 0; n < basis_set.nradmax; n++) {
            if (w_j >= 0)
                Zeff_cache(jj, n) = (1.0 - w_j) * Z(mu_A, n) + w_j * Z(mu_B, n);
            else
                Zeff_cache(jj, n) = Z(mu_j, n);
        }

        // ALCHEMY: raw radial functions; Z applied per-neighbour below
        basis_set.radial_functions.evaluate_raw(r_norm);
        basis_set.spherical_harmonics.compute_real_ylm(r_hat[0], r_hat[1], r_hat[2],
                                                       basis_set.lmax);

        for (n = 0; n < basis_set.nradmax; n++) {
            auto &A_lm = A(n);
            const DOUBLE_TYPE zeff = Zeff_cache(jj, n);    // ALCHEMY
            for (l = 0; l <= basis_set.lmax; l++) {
                Rraw_cache(jj, n, l) = fr(n, l) * basis_set.nnorm;    // ALCHEMY
                R = fr(n, l) * zeff * basis_set.nnorm;

                DR_cache(jj, n, l) = dfr(n, l) * zeff * basis_set.nnorm;
                R_cache(jj, n, l) = R;

                for (m = -l; m <= l; m++) {
                    Y = ylm(l, m);
                    A_lm(l, m) += R * Y;
                    Y_jj(l, m) = Y;
                    DY_jj(l, m) = dylm(l, m);
                }
            }
        }
    } //end loop over neighbours

    // ==================== ENERGY ====================

    //ALGORITHM 2: Basis functions B and density rho(p) calculation
    int func_ms_ind = 0;
    int func_ms_t_ind = 0;
    int num_ms_combs = 0;

    for (func_ind = 0; func_ind < total_basis_size; ++func_ind) {
        rank = ranks_flatten(func_ind);
        r = rank - 1;
        ns = ns_flatten(func_ind);
        ls = &ls_flatten(func_ind_to_ls(func_ind));

        num_ms_combs = num_ms_combs_flatten(func_ind);
        const auto ms_ind_shift = func_ind_to_ms_combs(func_ind);
        const auto gen_cgs_shift = func_ind_to_gen_cgs(func_ind);
        const auto coeff_shift = func_ind_to_coeff(func_ind);

        for (ms_ind = 0; ms_ind < num_ms_combs; ++ms_ind, ++func_ms_ind) {
            ms = &ms_combs_flatten(ms_ind_shift + ms_ind * rank);

            A_forward_prod(0) = 1;
            A_backward_prod(r) = 1;

            for (t = 0; t < rank; t++) {
                A_cache(t) = A(ns - 1, ls[t], ms[t]);
                A_forward_prod(t + 1) = A_forward_prod(t) * A_cache(t);
            }

            B = A_forward_prod(t);

            for (t = r; t >= 1; t--)
                A_backward_prod(t - 1) = A_backward_prod(t) * A_cache(t);

            for (t = 0; t < rank; ++t, ++func_ms_t_ind) {
                dB = A_forward_prod(t) * A_backward_prod(t);
                dB_flatten(func_ms_t_ind) = dB;
            }

            for (DENSITY_TYPE p = 0; p < ndensity; ++p) {
                // ALCHEMY: coeff_eff instead of coeff_flatten
                rhos(p) += B * gen_cgs_flatten(gen_cgs_shift + ms_ind) *
                           coeff_eff(coeff_shift + p);
                // ALCHEMY: density gradient wrt the central lambda,
                // d rho_p / d lambda_i = sum B * gen_cgs * (coeff_B - coeff_A)
                if (alch_central)
                    rho_delta(p) += B * gen_cgs_flatten(gen_cgs_shift + ms_ind) *
                                    (coeff_B.get_data(coeff_shift + p) -
                                     coeff_A.get_data(coeff_shift + p));
            }
        }
    }

    basis_set.FS_values_and_derivatives(rhos, evdwl, dF_drho, mu_basis);

    // ALCHEMY: central channel of dE_i/dlambda_i (chain rule through F,
    // plus the linear E0 mix; see lambda-force contract)
    if (alch_central) {
        for (DENSITY_TYPE p = 0; p < ndensity; ++p)
            dedlam_central += dF_drho(p) * rho_delta(p);
        dedlam_central = basis_set.scale * dedlam_central +
                         (basis_set.E0_shift.at(mu_B) - basis_set.E0_shift.at(mu_A));
    }

    //ALGORITHM 3: Weights and theta calculation
    func_ms_ind = 0;
    func_ms_t_ind = 0;
    DOUBLE_TYPE theta;
    for (func_ind = 0; func_ind < total_basis_size; ++func_ind) {
        rank = ranks_flatten(func_ind);
        ns = ns_flatten(func_ind);
        ls = &ls_flatten(func_ind_to_ls(func_ind));
        num_ms_combs = num_ms_combs_flatten(func_ind);
        const auto ms_ind_shift = func_ind_to_ms_combs(func_ind);
        const auto gen_cgs_shift = func_ind_to_gen_cgs(func_ind);
        const auto coeff_shift = func_ind_to_coeff(func_ind);

        for (ms_ind = 0; ms_ind < num_ms_combs; ++ms_ind, ++func_ms_ind) {
            ms = &ms_combs_flatten(ms_ind_shift + ms_ind * rank);

            theta = 0;
            for (DENSITY_TYPE p = 0; p < ndensity; ++p)
                // ALCHEMY: coeff_eff instead of coeff_flatten
                theta += dF_drho(p) * gen_cgs_flatten(gen_cgs_shift + ms_ind) *
                         coeff_eff(coeff_shift + p);

            for (t = 0; t < rank; ++t, ++func_ms_t_ind) {
                m_t = ms[t];
                dB = dB_flatten(func_ms_t_ind);
                weights(ns - 1, ls[t], m_t) += theta * dB;
            }
        }
    }

    // ==================== FORCES ====================
    for (jj = 0; jj < jnum_actual; ++jj) {
        r_hat = &rhats(jj, 0);
        inv_r_norm = inv_r_norms(jj);
        const auto &Y_cache_jj = Y_cache(jj);
        const auto &DY_cache_jj = DY_cache(jj);

        f_ji[0] = f_ji[1] = f_ji[2] = 0;

        // ALCHEMY: neighbour channel of dE_i/dlambda_j — same weights as
        // the forces, dotted with the radial VALUES carrying dZ = Z_B - Z_A
        // instead of the radial derivatives:
        //   dE_i/dlambda_j = scale * sum_nlm weights(n,l,m)
        //                          * fr_raw(n,l) * dZ(n) * Y_lm(r_hat)
        const bool alch_neigh = alch_wB(elements(jj), atom_indices(jj)) >= 0;
        DOUBLE_TYPE dedlam_j = 0;

        for (n = 0; n < basis_set.nradmax; n++) {
            const DOUBLE_TYPE dZ_n =
                alch_neigh ? Z(mu_B, n) - Z(mu_A, n) : 0.0;    // ALCHEMY
            for (l = 0; l <= basis_set.lmax; l++) {
                R_over_r = R_cache(jj, n, l) * inv_r_norm;
                DR = DR_cache(jj, n, l);
                const DOUBLE_TYPE Rraw_dZ = Rraw_cache(jj, n, l) * dZ_n;    // ALCHEMY

                for (m = -l; m <= l; m++) {
                    auto w = weights(n, l, m);
                    if (w == 0)
                        continue;
                    DY = DY_cache_jj(l, m);
                    Y_DR = Y_cache_jj(l, m) * DR;

                    grad_phi_nlm.a[0] = Y_DR * r_hat[0] + DY.a[0] * R_over_r;
                    grad_phi_nlm.a[1] = Y_DR * r_hat[1] + DY.a[1] * R_over_r;
                    grad_phi_nlm.a[2] = Y_DR * r_hat[2] + DY.a[2] * R_over_r;

                    f_ji[0] += w * grad_phi_nlm.a[0];
                    f_ji[1] += w * grad_phi_nlm.a[1];
                    f_ji[2] += w * grad_phi_nlm.a[2];

                    dedlam_j += w * Rraw_dZ * Y_cache_jj(l, m);    // ALCHEMY
                }
            }
        }
        neighbours_forces(neighbour_index_mapping(jj), 0) = basis_set.scale * f_ji[0];
        neighbours_forces(neighbour_index_mapping(jj), 1) = basis_set.scale * f_ji[1];
        neighbours_forces(neighbour_index_mapping(jj), 2) = basis_set.scale * f_ji[2];
        dedlam_neighbours(neighbour_index_mapping(jj)) = basis_set.scale * dedlam_j;    // ALCHEMY
    }

    // ALCHEMY: mixed E0 of the central atom
    DOUBLE_TYPE e0;
    if (alch_central)
        e0 = (1.0 - w_i) * basis_set.E0_shift.at(mu_A) + w_i * basis_set.E0_shift.at(mu_B);
    else
        e0 = basis_set.E0_shift.at(mu_i);

    e_atom = basis_set.scale * evdwl + basis_set.shift + e0;
}
