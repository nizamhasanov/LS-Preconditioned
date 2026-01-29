import numpy as np
from assembly import assemble_A

def test_matrix_properties():
    """Test condition number and positive definiteness of matrix A"""
    
    # Simple grid configuration
    Nx, Ny = 16, 16
    hx, hy = 1/Nx, 1/Ny

    print("MATRIX CONDITION NUMBER AND POSITIVE DEFINITENESS TEST")
    print("=" * 60)
    print(f"Grid: {Nx}×{Ny}, hx={hx:.4f}, hy={hy:.4f}")
    
    # Create coordinate arrays
    x = np.linspace(0, Nx*hx, Nx+1)
    y = np.linspace(0, Ny*hy, Ny+1)
    
    # Simple permeability functions
    def kx_func(x, y): return 1.0
    def ky_func(x, y): return 1.0
    
    # Assemble matrix
    A = assemble_A(Nx, Ny, hx, hy, x, y, kx_func, ky_func)

    # Convert to dense
    if hasattr(A, 'toarray'):
        A_dense = A.toarray()
    else:
        A_dense = A
    
    print(f"Matrix size: {A_dense.shape[0]}×{A_dense.shape[1]}")
    
    # Check condition number
    try:
        cond_num = np.linalg.cond(A_dense, 2)
        print(f"Condition number: {cond_num:.4e}")
        
        if cond_num < 1e2:
            status = "Well-conditioned"
        elif cond_num < 1e6:
            status = "Moderately conditioned"
        elif cond_num < 1e12:
            status = "Ill-conditioned"
        else:
            status = "Very ill-conditioned"
        
        print(f"Status: {status}")
        
        # Perform SVD (Singular Value Decomposition)
        try:
            print("\nSINGULAR VALUE DECOMPOSITION")
            print("-" * 30)
            
            # Compute SVD: A = U * S * V^T
            U, s, Vt = np.linalg.svd(A_dense, full_matrices=False)
            
            print(f"SVD computed successfully")
            print(f"U shape: {U.shape}")
            print(f"Singular values shape: {s.shape}")
            print(f"V^T shape: {Vt.shape}")
            
            # Analyze singular values
            print(f"\nSingular value analysis:")
            print(f"Number of singular values: {len(s)}")
            print(f"Largest singular value: {s[0]:.6e}")
            print(f"Smallest singular value: {s[-1]:.6e}")
            print(f"Ratio (largest/smallest): {s[0]/s[-1]:.6e}")
            
            # Check for numerical rank
            tolerance = 1e-12
            rank = np.sum(s > tolerance)
            print(f"Numerical rank (tol={tolerance}): {rank}")
            print(f"Matrix rank deficiency: {A_dense.shape[0] - rank}")
            
            # Condition number from SVD (more stable)
            cond_svd = s[0] / s[-1] if s[-1] > 1e-16 else np.inf
            print(f"Condition number (from SVD): {cond_svd:.6e}")
            
            # Check for zero/near-zero singular values
            near_zero = s < tolerance
            if np.any(near_zero):
                num_near_zero = np.sum(near_zero)
                print(f"\nWarning: {num_near_zero} singular values near zero")
                print(f"Matrix may be singular or nearly singular")
            else:
                print(f"\nAll singular values > {tolerance} (matrix is well-conditioned)")
                
        except Exception as e:
            print(f"SVD computation failed: {e}")
        
        # Compute matrix inverse
        try:
            print("\nCOMPUTING MATRIX INVERSE")
            print("-" * 30)
            
            # Check if matrix is invertible (non-singular)
            det = np.linalg.det(A_dense)
            print(f"Determinant: {det:.6e}")
            
            if abs(det) < 1e-14:
                print("Matrix is singular (non-invertible)")
            else:
                # Compute inverse
                A_inv = np.linalg.inv(A_dense)
                print(f"Inverse computed successfully")
                print(f"Inverse matrix size: {A_inv.shape[0]}×{A_inv.shape[1]}")
                
                # Verify inverse by checking A * A_inv ≈ I
                identity_check = A_dense @ A_inv
                identity_error = np.linalg.norm(identity_check - np.eye(A_dense.shape[0]), 'fro')
                print(f"Inverse verification error (||A*A_inv - I||_F): {identity_error:.6e}")
                
                if identity_error < 1e-10:
                    print("Inverse verification: PASSED")
                else:
                    print("Inverse verification: FAILED (numerical instability)")
                
                # Additional statistics about the inverse
                inv_cond_num = np.linalg.cond(A_inv, 2)
                print(f"Condition number of inverse: {inv_cond_num:.4e}")
                
        except np.linalg.LinAlgError as e:
            print(f"Matrix inversion failed: {e}")
        except Exception as e:
            print(f"Unexpected error during inversion: {e}")
        
    except Exception as e:
        print(f"Condition number calculation failed: {e}")
    
    # Check positive definiteness
    is_symmetric = np.allclose(A_dense, A_dense.T, rtol=1e-10)
    print(f"Symmetric: {'Yes' if is_symmetric else 'No'}")
    
    if is_symmetric:
        try:
            # Eigenvalue test
            eigenvals = np.linalg.eigvals(A_dense)
            min_eig = np.min(eigenvals.real)
            all_positive = np.all(eigenvals.real > 1e-12)
            
            print(f"Smallest eigenvalue: {min_eig:.6e}")
            print(f"All eigenvalues positive: {'Yes' if all_positive else 'No'}")
            
            # Cholesky test
            try:
                np.linalg.cholesky(A_dense)
                chol_success = True
            except:
                chol_success = False
            
            print(f"Cholesky decomposition: {'Success' if chol_success else 'Failed'}")
            
            is_pos_def = all_positive and chol_success
            print(f"RESULT: {'POSITIVE DEFINITE' if is_pos_def else 'NOT POSITIVE DEFINITE'}")
            
        except Exception as e:
            print(f"Positive definiteness test failed: {e}")
    else:
        print("RESULT: NOT POSITIVE DEFINITE (not symmetric)")

if __name__ == "__main__":
    test_matrix_properties()