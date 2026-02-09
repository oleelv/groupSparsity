#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: ole løseth elvetun
"""
import numpy as np
from scipy import sparse
from scipy.optimize import root_scalar
from scipy.sparse.linalg import LinearOperator, svds
import warnings

class groupSparsity:
    def __init__(
        self, 
        alpha: float = 1.0, 
        groups: list = None,
        group_weights = None, 
        solver: str = 'bcd', 
        max_iter: int = 100, 
        tol: float = 1e-5,
        verbose: bool = False
    ):
        """
        Group Sparsity Solver supporting Standard Matrix, LinearOperator, and Low-Rank inputs.
        
        Parameters:
        -----------
        alpha : float
            Regularization strength.
        groups : array-like
            1D array of group labels (e.g., [0, 0, 1, 1, 2]).
        group_weights : dict, array, or 'auto', optional
            - 'auto': Computes W_g = A_g.T @ A_g (Matrix weights).
            - dict: Custom Matrix weights {group_id: W_g}.
            - array: Scalar weights [w_0, w_1, ...].
            - None: Identity matrix (BCD) or 1.0 (FISTA).
        solver : str
            'bcd'   : Block Coordinate Descent (Best for matrices & matrix weights).
            'fista' : Fast Iterative Shrinkage (Best for LinearOperators & scalar weights).
        """
        self.alpha = alpha
        self.groups = np.array(groups) if groups is not None else None
        self.group_weights = group_weights
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.coef_ = None
        self._L = None # Cache for Lipschitz constant

    def fit(self, A, b):
        """
        Fits the model.
        
        Parameters:
        -----------
        A : Input Data
            - tuple (L, R) : Implicit Low-Rank A = L @ R. Uses Optimized Low-Rank BCD.
            - sparse matrix / ndarray : Uses Standard BCD.
            - LinearOperator : Uses FISTA.
        b : array-like
            data.
        """
        # --- 1. Dimension & Group Setup ---
        if isinstance(A, tuple):
            n_features = A[1].shape[1]
        else:
            n_features = A.shape[1]
            
        if self.groups is None:
            self.groups = np.arange(n_features)
            
        # --- 2. Dispatch Logic ---
        
        # Case A: Low-Rank Factorization A = L @ R (e.g., B_pinv @ B)
        if isinstance(A, tuple) and len(A) == 2:
            if self.verbose: print("Input detected as Low-Rank Factorization (L, R). Using LR-BCD.")
            # Unpack L (n x m) and R (m x n)
            return self._solve_bcd_low_rank(A[0], A[1], b)

        # Case B: Standard Block Coordinate Descent
        elif self.solver == 'bcd':
            if isinstance(A, LinearOperator) and not sparse.issparse(A):
                warnings.warn("Using BCD on a generic LinearOperator is inefficient. Consider solver='fista'.")
            return self._solve_bcd_standard(A, b)

        # Case C: FISTA (Gradient Descent)
        elif self.solver == 'fista':
            return self._solve_fista(A, b)

        else:
            raise ValueError(f"Unknown solver: {self.solver}")

    def predict(self, A):
        """Computes A @ coef_"""
        if self.coef_ is None:
            raise RuntimeError("Model not fitted.")
            
        if isinstance(A, tuple):
            # A = L @ R
            return A[0] @ (A[1] @ self.coef_)
        elif isinstance(A, LinearOperator):
            return A.dot(self.coef_)
        else:
            return A @ self.coef_

    # =========================================================================
    #  SOLVER 1: Low-Rank BCD (Optimized for A = L @ R)
    #  Complexity: O(m^2) per step instead of O(n * group_size)
    # =========================================================================
    def _solve_bcd_low_rank(self, L, R, b):
        n_samples, m_rank = L.shape
        _, n_features = R.shape
        unique_groups = np.unique(self.groups)

        # 1. Precompute M = L.T @ L (m x m)
        if self.verbose: print(f"Precomputing Low-Rank operators (Rank m={m_rank})...")
        if sparse.issparse(L):
            M = (L.T @ L).toarray()
        else:
            M = L.T @ L

        # 2. Precompute Weights & Lipschitz
        # W_g = R_g.T @ M @ R_g
        if self.verbose: print("Precomputing group weights...")
        W_eig_cache = {}
        Lipschitz_g = {}
        
        if sparse.issparse(R) and R.format != 'csc':
            R = R.tocsc()

        for g in unique_groups:
            idx = np.where(self.groups == g)[0]
            R_g = R[:, idx]
            
            # Compute W_g = (L R_g)^T (L R_g) = R_g^T M R_g
            if sparse.issparse(R_g):
                MR_g = M @ R_g
                W_g = R_g.T @ MR_g
            else:
                W_g = R_g.T @ M @ R_g
                
            # Eigen-decomposition for Proximal Operator
            # Use eigh since W_g is symmetric
            vals, vecs = np.linalg.eigh(W_g)
            vals = np.maximum(vals, 0.0) # Clip numeric noise
            
            W_eig_cache[g] = {'Q': vecs, 'Lambda': vals}
            
            # Lipschitz is the spectral norm of W_g
            Lipschitz_g[g] = np.max(vals) if len(vals) > 0 else 0.0

        # 3. Initialization
        x = np.zeros(n_features)
        
        # Latent Residual 'h' = L.T @ (Ax - b)
        # At x=0, h = -L.T @ b
        h = -L.T @ b
        
        active_groups = unique_groups.tolist()

        # 4. Main Loop
        if self.verbose: print(f"{'Pass':<5} | {'Active':<8} | {'Rel Change':<12}")
        
        for k in range(1, self.max_iter + 1):
            max_dx = 0.0
            x_old_norm = np.linalg.norm(x)
            
            groups_to_scan = unique_groups if (k == 1 or k % 10 == 0) else active_groups
            new_active_set = []
            
            for g in groups_to_scan:
                idx = np.where(self.groups == g)[0]
                if Lipschitz_g[g] < 1e-12: continue

                R_g = R[:, idx]
                x_g_old = x[idx]
                
                # Gradient: R_g.T @ h
                grad_g = R_g.T @ h
                
                # Proximal Step
                z = x_g_old - (1.0 / Lipschitz_g[g]) * grad_g
                alpha_eff = self.alpha / Lipschitz_g[g]
                
                x_g_new = self._solve_prox_matrix_weight(z, W_eig_cache[g], alpha_eff)
                
                # Update
                delta_x = x_g_new - x_g_old
                norm_delta = np.linalg.norm(delta_x)
                
                if norm_delta > 1e-12:
                    x[idx] = x_g_new
                    # Update Latent Residual h: h += M @ R_g @ delta
                    # This keeps the residual update in the small m x m space
                    update_vec = R_g @ delta_x
                    h += M @ update_vec
                    
                    max_dx = max(max_dx, norm_delta)
                    new_active_set.append(g)
                elif np.linalg.norm(x_g_new) > 0:
                    new_active_set.append(g)
            
            active_groups = np.unique(new_active_set)
            rel_change = max_dx / (x_old_norm + 1e-12)
            
            if self.verbose and k % 10 == 0: print(f"{k:<5} | {len(active_groups):<8} | {rel_change:.2e}")
            if rel_change < self.tol and k > 1: 
                print(f"Convergence reached after: {k:<5} iterations!")
                break
            
            if k == self.max_iter:
                print(f"The method failed to converge to tolerance level within {self.max_iter:<5} iterations. I will go ahead and return last iterate nevertheless.")
            
        self.coef_ = x
        return self

    # =========================================================================
    #  SOLVER 2: Standard BCD (For explicit Matrices)
    # =========================================================================
    def _solve_bcd_standard(self, A, b):
        n_samples, n_features = A.shape
        unique_groups = np.unique(self.groups)
        
        # Optimize sparse format
        if sparse.issparse(A) and A.format != 'csc':
            if self.verbose: print("Converting sparse matrix to CSC...")
            A = A.tocsc()

        # 1. Weights & Lipschitz Setup
        if self.verbose: print("Precomputing Standard BCD weights...")
        W_eig_cache = {}
        L_g = {}
        
        for g in unique_groups:
            idx = np.where(self.groups == g)[0]
            A_g = A[:, idx]
            
            # Lipschitz
            if sparse.issparse(A_g):
                L_g[g] = sparse.linalg.norm(A_g)**2
            else:
                L_g[g] = np.linalg.norm(A_g)**2
                
            # Weight Matrix W_g
            # If auto, we compute A_g.T @ A_g. If dict, use it. If None, Identity.
            if self.group_weights == 'auto':
                if sparse.issparse(A_g):
                    W_g = (A_g.T @ A_g).toarray()
                else:
                    W_g = A_g.T @ A_g
            elif isinstance(self.group_weights, dict):
                W_g = self.group_weights[g]
            else:
                # Default Identity
                W_g = np.eye(len(idx))

            # Eigen-decomposition
            vals, vecs = np.linalg.eigh(W_g)
            vals = np.maximum(vals, 0.0)
            W_eig_cache[g] = {'Q': vecs, 'Lambda': vals}

        # 2. Loop
        x = np.zeros(n_features)
        r = -b.copy()
        active_groups = unique_groups.tolist()

        if self.verbose: print(f"{'Pass':<5} | {'Active':<8} | {'Rel Change':<12}")
        
        for k in range(1, self.max_iter + 1):
            max_dx = 0.0
            x_old_norm = np.linalg.norm(x)
            groups_to_scan = unique_groups if (k == 1 or k % 10 == 0) else active_groups
            new_active_set = []
            
            for g in groups_to_scan:
                idx = np.where(self.groups == g)[0]
                if L_g[g] < 1e-12: continue
                
                A_g = A[:, idx]
                x_g_old = x[idx]
                
                # Gradient: A_g.T @ r
                grad_g = A_g.T @ r
                
                z = x_g_old - (1.0 / L_g[g]) * grad_g
                alpha_eff = self.alpha / L_g[g]
                
                x_g_new = self._solve_prox_matrix_weight(z, W_eig_cache[g], alpha_eff)
                
                delta_x = x_g_new - x_g_old
                norm_delta = np.linalg.norm(delta_x)
                
                if norm_delta > 1e-12:
                    x[idx] = x_g_new
                    r += A_g @ delta_x
                    max_dx = max(max_dx, norm_delta)
                    new_active_set.append(g)
                elif np.linalg.norm(x_g_new) > 0:
                    new_active_set.append(g)
                    
            active_groups = np.unique(new_active_set)
            rel_change = max_dx / (x_old_norm + 1e-12)
            
            if self.verbose and k % 10 == 0: print(f"{k:<5} | {len(active_groups):<8} | {rel_change:.2e}")
            if rel_change < self.tol and k > 1: 
                print(f"Convergence reached after: {k:<5} iterations!")
                break
            
            if k == self.max_iter:
                print(f"The method failed to converge to tolerance level within {self.max_iter:<5} iterations. I will go ahead and return last iterate nevertheless.")
            
        self.coef_ = x
        return self

    # =========================================================================
    #  SOLVER 3: FISTA (For Generic LinearOperators)
    # =========================================================================
    def _solve_fista(self, A, b):
        if self.verbose: print("Starting FISTA Solver...")
        n_features = A.shape[1]
        
        # 1. Lipschitz Estimation
        if self._L is None:
            if self.verbose: print("Estimating Lipschitz Constant...")
            self._L = self._estimate_lipschitz(A)
            
        step_size = 1.0 / self._L
        
        # 2. Weights Setup (Scalar assumption for FISTA)
        unique_groups = np.unique(self.groups)
        if self.group_weights is None:
            w_map = {g: 1.0 for g in unique_groups}
        elif isinstance(self.group_weights, (list, np.ndarray)):
            w_map = dict(zip(unique_groups, self.group_weights))
        else:
            if self.verbose: print("Warning: Matrix weights passed to FISTA. Using norms.")
            w_map = {g: 1.0 for g in unique_groups} # Fallback
            
        x = np.zeros(n_features)
        y = np.zeros(n_features)
        t = 1.0
        
        for i in range(self.max_iter):
            x_old = x.copy()
            
            # Gradient
            if isinstance(A, LinearOperator):
                grad = A.rmatvec(A.dot(y) - b)
            else:
                grad = A.T @ (A @ y - b)
                
            z = y - step_size * grad
            
            # Proximal
            x = self._proximal_scalar(z, step_size, w_map)
            
            # Momentum
            t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
            y = x + ((t - 1) / t_new) * (x - x_old)
            t = t_new
            
            diff = np.linalg.norm(x - x_old)
            if self.verbose and i % 10 == 0:
                print(f"Iter {i}: diff {diff:.2e}")
            if diff < self.tol * (np.linalg.norm(x) + 1e-10):
                break
                
        self.coef_ = x
        return self

    # =========================================================================
    #  HELPERS: Proximal Operators & Math
    # =========================================================================
    def _solve_prox_matrix_weight(self, v_g, W_eig, alpha):
        """
        Solves argmin_u 0.5||u-v||^2 + alpha * sqrt(u' W u)
        Uses Secular Equation via Root Finding.
        """
        Q, Lambda = W_eig['Q'], W_eig['Lambda']
        
        # Rotate to eigenspace
        z = Q.T @ v_g
        
        # Dual Norm Check (Zero Solution?)
        # Condition: || diag(1/sqrt(Lambda)) * z ||_2 <= alpha
        # Handle zero eigenvalues carefully
        mask = Lambda > 1e-12
        if np.sum(mask) == 0: return v_g # Zero weight matrix?
        
        dual_norm_sq = np.sum((z[mask]**2) / Lambda[mask])
        if np.sqrt(dual_norm_sq) <= alpha:
            return np.zeros_like(v_g)
            
        # Secular Equation
        def secular_eq(c):
            denom = (1 + (alpha / c) * Lambda)**2
            return np.sum((z**2 * Lambda) / denom) - c**2
            
        upper = np.sqrt(np.sum(z**2 * Lambda))
        try:
            # Brentq is robust
            res = root_scalar(secular_eq, bracket=[1e-9, upper], method='brentq')
            c_star = res.root
        except:
            c_star = upper 

        coeffs = 1.0 / (1 + (alpha / c_star) * Lambda)
        return Q @ (coeffs * z)

    def _proximal_scalar(self, x, step_size, w_map):
        x_out = x.copy()
        for g, w in w_map.items():
            idx = np.where(self.groups == g)[0]
            norm_g = np.linalg.norm(x[idx])
            thresh = self.alpha * w * step_size
            scale = max(0, 1 - thresh/norm_g) if norm_g > 0 else 0
            x_out[idx] *= scale
        return x_out

    def _estimate_lipschitz(self, A):
        if sparse.issparse(A) or isinstance(A, np.ndarray):
            return svds(A, k=1, return_singular_vectors=False)[0]**2
        rng = np.random.RandomState(42)
        v = rng.randn(A.shape[1])
        v /= np.linalg.norm(v)
        for _ in range(10):
            v = A.rmatvec(A.dot(v))
            v /= np.linalg.norm(v)
        return np.linalg.norm(A.dot(v))**2 * 1.1