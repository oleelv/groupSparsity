#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 14:54:48 2026

@author: ole
"""
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.sparse.linalg import LinearOperator, svds
from groupSparsity import groupSparsity


def load_matrix():
    data_dict = scipy.io.loadmat('data.mat')
    
    # Extract your matrix (it will be a numpy array)
    A = data_dict['A']
    
    return A

def create_groups(n):
    """
    Generates group labels for a vector of length 3n.
    
    Logic:
    Group i contains indices [i, i+n, i+2*n].
    
    This implies:
    - Features 0 to n-1   belong to Groups 0 to n-1
    - Features n to 2n-1  belong to Groups 0 to n-1
    - Features 2n to 3n-1 belong to Groups 0 to n-1
    
    Parameters:
    -----------
    n : int
        Number of base elements.
        
    Returns:
    --------
    groups : np.ndarray
        Array of shape (3*n,) containing group labels.
    """
    # Create labels [0, 1, ..., n-1]
    base_labels = np.arange(n)
    
    # Repeat them 3 times
    # Result: [0, 1, ..., n-1, 0, 1, ..., n-1, 0, 1, ..., n-1]
    groups = np.tile(base_labels, 3)
    
    return groups

def generate_synthetic_source(n, seed=None):
    """
    Generates a synthetic signal 'x' where exactly one group is active.
    
    The group structure matches the logic:
    Group 'a' consists of indices [a, a+n, a+2n].
    
    Parameters:
    -----------
    n : int
        Number of base elements (Total feature size will be 3*n).
    seed : int, optional
        Random seed for reproducibility.
        
    Returns:
    --------
    x : (3n,) np.ndarray
        The true sparse signal.
    b : (m,) np.ndarray (only if A is provided)
        The observed data.
    """
    if seed is not None:
        np.random.seed(seed)
        
    # 1. Draw one active group 'a' between 0 and n-1
    a = np.random.randint(0, n)
    
    # 2. Generate random coefficients (c1, c2, c3)
    # To get a random vector on the unit sphere, draw from Normal(0,1) and normalize.
    coeffs = np.random.randn(3)
    coeffs /= np.linalg.norm(coeffs)
    
    # 3. Construct the full signal vector x
    x = np.zeros(3 * n)
    
    # Indices corresponding to group 'a': [a, a+n, a+2n]
    indices = [a, a + n, a + 2 * n]
    
    x[indices] = coeffs
    
    print(f"Generated signal with active group index: {a}")
    print(f"Active coefficients: {coeffs}")

    return x, a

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

def plot_group_lasso_results(x_true, x_est, n, title="Group Lasso Recovery"):
    """
    Visualizes the true vs recovered signals for the 3-component group structure.
    
    Parameters:
    -----------
    x_true : (3n,) array
        The Ground Truth signal.
    x_est : (3n,) array
        The estimated signal (solver.coef_).
    n : int
        Number of base elements (groups).
    """
    # 1. Compute Group Norms (Amplitudes)
    # Group i consists of indices [i, i+n, i+2n]
    # We want to calculate sqrt(x[i]^2 + x[i+n]^2 + x[i+2n]^2) for all i
    
    # Reshape x into (3, n) to easily compute norms across the first axis
    # The data is arranged as [part1... | part2... | part3...]
    # We want to stack them vertically.
    
    # x_reshaped shape will be (3, n)
    x_true_mat = x_true.reshape(3, n) 
    x_est_mat = x_est.reshape(3, n)
    
    # Compute norms along axis 0 (down the columns)
    true_norms = np.linalg.norm(x_true_mat, axis=0)
    est_norms = np.linalg.norm(x_est_mat, axis=0)
    
    # 2. Setup Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # --- Plot 1: Group Amplitudes (The "Sparsity Pattern") ---
    ax = axes[0]
    ax.set_title(f"{title} - Group Amplitudes")
    
    # Plot 'True' as stems (Black)
    markerline, stemlines, baseline = ax.stem(
        np.arange(n), true_norms, 
        linefmt='k-', markerfmt='ko', basefmt='k-'
    )
    plt.setp(stemlines, 'linewidth', 2, 'alpha', 0.5, 'label', 'True Group Norm')
    plt.setp(markerline, 'label', 'True Source')
    
    # Plot 'Estimated' as stems (Red, slightly offset or just overlaid)
    # We use a slightly different style to distinguish
    markerline, stemlines, baseline = ax.stem(
        np.arange(n), est_norms, 
        linefmt='r--', markerfmt='rx', basefmt='r-'
    )
    plt.setp(stemlines, 'linewidth', 1.5, 'alpha', 0.8, 'label', 'Recovered Norm')
    plt.setp(markerline, 'markersize', 8, 'label', 'Recovered')
    
    ax.set_ylabel("Group Norm ||x_g||_2")
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # --- Plot 2: Raw Component Details (Zoom on Active Area) ---
    ax = axes[1]
    ax.set_title("Raw Coefficients (Component 1, 2, 3)")
    
    # We plot the 3 components separated slightly or just overlaid
    # Let's plot the estimated signal overlaid on true
    
    ax.plot(x_true, 'k', linewidth=2, alpha=0.4, label='True x (Raw)')
    ax.plot(x_est, 'r--', linewidth=1.5, label='Recovered x')
    
    # Highlight the True Active Group area
    active_idx = np.argmax(true_norms)
    ax.axvline(active_idx, color='g', linestyle=':', alpha=0.5)
    ax.axvline(active_idx + n, color='g', linestyle=':', alpha=0.5)
    ax.axvline(active_idx + 2*n, color='g', linestyle=':', alpha=0.5)
    
    ax.set_xlabel("Feature Index (0 to 3n)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    
    A = load_matrix()
    n = A.shape[1] // 3

    groups = create_groups(n)    
    x, a = generate_synthetic_source(n)

    b = A.dot(x)

    solver = groupSparsity(
        alpha=0.005,           # Regularization strength
        groups=groups,
        group_weights='auto',
        max_iter=1000,
        tol=1e-5,
        verbose=True
    )
    
    # Compute B = A_k^dagger 
    A_pkinv = compute_truncated_pinv(A, 100)

    print("Fitting Model...")
    # Note: the call depends on which choice of operator 
    #solver.fit(A, b)
    solver.fit( (A_pkinv, A), A_pkinv @ b)
    
    print("Solver finished.")

    # --- 5. Visualization ---
    print("Plotting results...")
    plot_group_lasso_results(x, solver.coef_, n)

if __name__ == "__main__":
    main()    