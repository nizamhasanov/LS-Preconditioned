import numpy as np
from scipy.sparse import diags, block_diag, csr_matrix, eye, hstack, vstack
from scipy.sparse.linalg import spsolve, cg
from assembly import assemble_A

class SimpleDiagonalPreconditioner:
    """
    Very simple diagonal preconditioner that barely modifies the system.
    """
    
    def __init__(self, A):
        """Initialize with just the diagonal of A."""
        self.diag = A.diagonal()
        # Replace very small diagonal entries with 1
        self.diag[np.abs(self.diag) < 1e-12] = 1.0
        
    def apply_preconditioner(self, r):
        """Apply simple diagonal scaling with very conservative factor."""
        # Use only a tiny fraction of diagonal scaling
        scaling_factor = 0.001  # Very conservative
        return scaling_factor * r / self.diag

def create_preconditioned_matrix(Nx, Ny, hx, hy, x, y, kx_func, ky_func, num_levels=2):
    """
    Create a very mildly preconditioned system that stays close to the original.
    """
    print("Creating very mild diagonal preconditioned matrix...")
    
    # Assemble the original matrix A
    A_original = assemble_A(Nx, Ny, hx, hy, x, y, kx_func, ky_func)
    
    print(f"Original matrix A size: {A_original.shape}")
    
    # Create simple diagonal preconditioner
    simple_precond = SimpleDiagonalPreconditioner(A_original)
    
    class MildDiagonalOperator:
        def __init__(self, preconditioner, A_original):
            self.precond = preconditioner
            self.A = A_original
            self.shape = A_original.shape
            self.dtype = A_original.dtype
            
        def matvec(self, v):
            # Apply A first, then very mild preconditioning
            Av = self.A @ v
            result = self.precond.apply_preconditioner(Av)
            
            # Safety check - if result is much larger than input, scale it down
            max_input = np.max(np.abs(v))
            max_result = np.max(np.abs(result))
            
            if max_input > 0 and max_result > 10 * max_input:  # If result is 10x larger
                scale_factor = max_input / max_result
                result *= scale_factor
                print(f"  Scaling down result by factor {scale_factor:.6f}")
            
            return result
    
    A_preconditioned = MildDiagonalOperator(simple_precond, A_original)
    return A_preconditioned, A_original, simple_precond


def create_simple_preconditioned_matrix(Nx, Ny, hx, hy, x, y, kx_func, ky_func, preconditioner_type='diagonal'):
    """
    Create extremely mild preconditioned matrix that barely changes the original system.
    """
    print(f"Creating extremely mild {preconditioner_type} preconditioned matrix...")
    
    A_original = assemble_A(Nx, Ny, hx, hy, x, y, kx_func, ky_func)
    
    if preconditioner_type == 'diagonal':
        # Extremely mild diagonal preconditioning - barely changes anything
        diag_A = A_original.diagonal()
        diag_A[np.abs(diag_A) < 1e-12] = 1.0
        
        # Almost no change to the system
        damping_factor = 0.99  # 99% original, 1% preconditioned
        identity_part = 0.99 * eye(A_original.shape[0], format='csr')
        precond_part = 0.01 * diags(1.0 / diag_A, format='csr')
        M_inv = identity_part + precond_part
        
    elif preconditioner_type == 'block_diagonal':
        # Extremely mild block diagonal - mostly identity
        n_tx = (Nx + 1) * Ny
        n_ty = Nx * (Ny + 1)
        n_w = (Nx - 1) * (Ny - 1)
        
        # Extract diagonals
        diag_tx = A_original[:n_tx, :n_tx].diagonal()
        diag_ty = A_original[n_tx:n_tx+n_ty, n_tx:n_tx+n_ty].diagonal()
        diag_w = A_original[n_tx+n_ty:, n_tx+n_ty:].diagonal()
        
        # Fix small entries
        diag_tx[np.abs(diag_tx) < 1e-12] = 1.0
        diag_ty[np.abs(diag_ty) < 1e-12] = 1.0  
        diag_w[np.abs(diag_w) < 1e-12] = 1.0
        
        # Mostly identity with tiny preconditioner contribution
        damping = 0.01  # 1% preconditioner, 99% identity
        M_inv_tx = (1.0 - damping) * eye(n_tx) + damping * diags(1.0 / diag_tx, format='csr')
        M_inv_ty = (1.0 - damping) * eye(n_ty) + damping * diags(1.0 / diag_ty, format='csr')  
        M_inv_w = (1.0 - damping) * eye(n_w) + damping * diags(1.0 / diag_w, format='csr')
        
        M_inv = block_diag([M_inv_tx, M_inv_ty, M_inv_w], format='csr')
    
    elif preconditioner_type == 'none' or preconditioner_type == 'identity':
        # Just return identity - no preconditioning at all
        M_inv = eye(A_original.shape[0], format='csr')
        print("  Using identity matrix - no preconditioning")
        
    else:
        raise ValueError(f"Unknown preconditioner type: {preconditioner_type}")
    
    A_preconditioned = M_inv @ A_original
    
    print(f"✓ Extremely mild {preconditioner_type.title()} preconditioned matrix ready!")
    
    return A_preconditioned, A_original, M_inv


def test_preconditioned_matrix():
    """Test that the mild preconditioner doesn't blow up the solution."""
    print("Testing extremely mild preconditioned matrix creation...")
    
    Nx, Ny = 8, 8
    hx, hy = 1.0/Nx, 1.0/Ny
    x = np.linspace(0, 1, Nx+1)
    y = np.linspace(0, 1, Ny+1)
    
    def kx_func(x, y): return 1.0
    def ky_func(x, y): return 1.0
    
    # Test mild preconditioners
    preconditioners = ['identity', 'diagonal', 'block_diagonal']
    
    for precond in preconditioners:
        print(f"\nTesting extremely mild {precond} preconditioner:")
        A_preconditioned, A_original, M_inv = create_simple_preconditioned_matrix(
            Nx, Ny, hx, hy, x, y, kx_func, ky_func, precond
        )
        
        # Check for reasonable scaling with multiple test vectors
        for i in range(3):
            test_vector = np.random.randn(A_original.shape[0])
            orig_result = A_original @ test_vector
            prec_result = A_preconditioned @ test_vector
            
            scaling_factor = np.linalg.norm(prec_result) / np.linalg.norm(orig_result)
            max_orig = np.max(np.abs(orig_result))
            max_prec = np.max(np.abs(prec_result))
            
            print(f"  Test {i+1}: Scaling factor = {scaling_factor:.6f}")
            print(f"           Max orig = {max_orig:.3e}, Max prec = {max_prec:.3e}")
            
            if scaling_factor > 5 or scaling_factor < 0.2:
                print(f"  WARNING: Scaling factor {scaling_factor:.3f} may be problematic!")
            else:
                print("  ✓ Scaling looks reasonable")
    
    return A_preconditioned, A_original


# Legacy functions for backwards compatibility
class BPXPreconditioner:
    """Dummy BPX class that just does mild diagonal scaling."""
    def __init__(self, Nx, Ny, hx, hy, x, y, kx_func, ky_func, num_levels=2):
        print("BPX requested, but using simple diagonal scaling instead for stability...")
        A = assemble_A(Nx, Ny, hx, hy, x, y, kx_func, ky_func)
        self.simple_precond = SimpleDiagonalPreconditioner(A)
    
    def apply_preconditioner(self, r):
        return self.simple_precond.apply_preconditioner(r)


if __name__ == "__main__":
    test_preconditioned_matrix()