#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: ole løseth elvetun
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import LinearOperator, svds

from groupSparsity import groupSparsity

def create_synthetic_problem(n_samples=100, n_features=200, n_groups=20, noise_level=0.1):
    """
    Generates a problem where the true signal 'x' has 'group sparsity'.
    Only a few groups are active (non-zero).
    """
    np.random.seed(42)
    
    # 1. Define Group Structure
    # Assign features to groups sequentially (e.g., indices 0-9 are group 0)
    group_size = n_features // n_groups
    groups = np.repeat(np.arange(n_groups), group_size)
    
    # 2. Create True Coefficients
    # We will activate only 3 groups out of 20: Group 0, 2, and 5
    true_coef = np.zeros(n_features)
    active_groups = [0, 20, 150]
    
    print(f"Active Groups: {active_groups}")
    
    for g in active_groups:
        indices = np.where(groups == g)[0]
        # Assign random values to these active indices
        true_coef[indices] = np.random.randn(len(indices))
        
    # 3. Create Random Forward Matrix A (Simulation of a physical operator)
    A_dense = np.random.randn(n_samples, n_features)
    
    # 4. Generate Data b = Ax + noise
    b = A_dense @ true_coef
    b += noise_level * np.random.randn(n_samples)
        
    return A_dense, b, true_coef, groups


def compute_truncated_pinv(B, k):
    """
    Computes the truncated pseudoinverse B_k_dagger using rank-k SVD.
    
    Parameters:
    -----------
    B : (m, n) matrix (dense or sparse)
    k : int, Rank to truncate to
    
    Returns:
    --------
    B_k_pinv : (n, m) matrix
    """
    # 1. Compute Truncated SVD
    # svds returns singular values in increasing order, so we flip them
    u, s, vt = svds(B, k=k)
    
    # Flip to descending order (standard convention)
    u = u[:, ::-1]
    s = s[::-1]
    vt = vt[::-1, :]
    
    # 2. Invert Singular Values
    # Avoid division by zero (though svds usually returns positive values)
    s_inv = 1.0 / np.maximum(s, 1e-15)
    
    # 3. Construct Pseudoinverse
    # B_dagger = V * S_inv * U.T
    # We multiply: (V * S_inv) @ U.T
    # Note: vt is V.T, so vt.T is V
    
    # Efficient broadcasting: V * s_inv is equivalent to scaling columns of V
    V_scaled = vt.T * s_inv
    
    # Final multiplication: (n x k) @ (k x m) -> (n x m)
    B_k_pinv = V_scaled @ u.T
    
    return B_k_pinv

def main():
    # --- 1. Problem Setup ---
    n_samples = 100
    n_features = 2000
    n_groups = 200
    A_dense, b, true_coef, groups = create_synthetic_problem(n_samples, n_features, n_groups, .01)

    # --- 3. Define Weights ---
    # Weights allow us to penalize some groups more than others.
    # Example: Let's trust Group 5 more (less penalty)
    unique_groups = np.unique(groups)
    weights = np.ones(len(unique_groups))
    weights[5] = 0.5  # Half the penalty for group 5
    
    A_dense_pkinv = compute_truncated_pinv(A_dense, 50)
    
    # --- 4. Initialize and Run Solver ---
    print("\nInitializing Solver...")
    solver = groupSparsity(
        alpha=0.005,           # Regularization strength
        groups=groups,
        group_weights='auto',
        max_iter=1000,
        tol=1e-5
    )

    print("Fitting Model...")
    # Note: the call depends on which choice of operator 
    #solver.fit(A_dense, b)
    solver.fit( (A_dense_pkinv, A_dense), A_dense_pkinv @ b)
    
    print("Solver finished.")

    # --- 5. Visualization ---
    print("Plotting results...")
    plt.figure(figsize=(12, 8))
    
    # Top Panel: True Signal vs Recovered Signal
    plt.subplot(2, 1, 1)
    plt.title("True vs Recovered Coefficients (Group Sparse)")
    plt.plot(true_coef, 'k-', linewidth=2, label='True Signal', alpha=0.6)
    plt.plot(solver.coef_, 'r--', linewidth=1.5, label='Recovered (Group Lasso)')
    
    # Highlight the groups visually
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if g % 2 == 0: # Shade every other group for visibility
            plt.axvspan(idx[0], idx[-1], color='gray', alpha=0.1)
            
    plt.legend()
    plt.ylabel("Amplitude")
    
    # Bottom Panel: Residuals
    plt.subplot(2, 1, 2)
    plt.title("Residual (True - Recovered)")
    plt.plot(true_coef - solver.coef_, 'b-')
    plt.hlines(0, 0, n_features, colors='k', alpha=0.5)
    plt.xlabel("Feature Index")
    plt.ylabel("Error")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()