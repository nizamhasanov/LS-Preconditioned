import numpy as np
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import time
from assembly import assemble_A, assemble_F

# Fix font issue for Greek characters
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

# --- Problem data ---
def q1x(x, y): return 0.0
def q1y(x, y): return 0.0
def q2(x, y): return (6.0 * x - 2.0 + np.pi**2 * x**2 * (1 - x)) * np.sin(np.pi * y)
def kx_func(x, y): return 1.0
def ky_func(x, y): return 1.0  

def solve(Nx, Ny, Lx, Ly):
    """
    Solve the least-squares system.
    """
    hx, hy = Lx/Nx, Ly/Ny
    x = np.linspace(0, Lx, Nx+1)
    y = np.linspace(0, Ly, Ny+1)

    n_tx = (Nx+1)*Ny
    n_ty =  Nx*(Ny+1)
    n_w  = (Nx-1)*(Ny-1)
    n_total = n_tx + n_ty + n_w

    print(f"System size: {n_total}")
    print(f"Grid: {Nx}×{Ny}")
    
    # Assemble system matrix and RHS
    A = assemble_A(Nx, Ny, hx, hy, x, y, kx_func, ky_func)
    F = assemble_F(Nx, Ny, hx, hy,
                   n_tx, n_ty, n_total,
                   x, y,
                   q1x, q1y, q2,
                   kx_func, ky_func)

    print("Solving system A * η = F...")
    start_time = time.time()
    η, info = spla.cg(A, F, rtol=1e-12, maxiter=50000)
    solve_time = time.time() - start_time

    # Report solver status
    if info == 0:
        print(f"✓ CG converged successfully!")
    elif info > 0:
        print(f"✗ CG did not converge in {info} iterations")
    else:
        print(f"✗ CG failed with error code {info}")
    
    print(f"Solve time: {solve_time:.3f} seconds")

    # Extract solution components
    w = η[n_tx+n_ty:]
    tau_x = η[:n_tx]
    tau_y = η[n_tx:n_tx+n_ty]

    # Compute exact solution and errors
    xi = x[1:-1]  # interior grid points
    yi = y[1:-1]  # interior grid points
    xo = x[:]
    yo = y[:]

    Xi, Yi = np.meshgrid(xi, yi, indexing='xy')
    
    # Compute exact tau solutions at correct grid locations
    y_mid = (yo[:-1] + yo[1:]) / 2  # midpoints between y nodes
    Xi_x, Yi_x = np.meshgrid(xo, y_mid, indexing='xy')  # shape (Ny, Nx+1)
    tau_x_exact = (3*Xi_x**2 - 2*Xi_x) * np.sin(np.pi * Yi_x)
    
    x_mid = (xo[:-1] + xo[1:]) / 2  # midpoints between x nodes
    Xi_y, Yi_y = np.meshgrid(x_mid, yo, indexing='ij')  # shape (Nx, Ny+1) - ij for upward counting
    tau_y_exact = -np.pi * Xi_y**2 * (1 - Xi_y) * np.cos(np.pi * Yi_y)
    
    P_exact = Xi**2 * (1 - Xi) * np.sin(np.pi * Yi)
    P_exact = P_exact.flatten()
    
    # Compute L2 errors for all variables
    error_w = w - P_exact
    L2_error_w = np.sqrt(np.sum(error_w**2) * hx * hy)
    
    # Reshape tau arrays for error computation
    tau_x_2D = tau_x.reshape((Ny, Nx+1))
    tau_y_2D = tau_y.reshape((Nx, Ny+1))
    
    # Compute tau errors
    error_tau_x = tau_x_2D - tau_x_exact
    error_tau_y = tau_y_2D - tau_y_exact
    
    L2_error_tau_x = np.sqrt(np.sum(error_tau_x**2) * hx * hy)
    L2_error_tau_y = np.sqrt(np.sum(error_tau_y**2) * hx * hy)
    
    # Print results
    print(f"L2 error w     = {L2_error_w:.6e}")
    print(f"L2 error tau_x = {L2_error_tau_x:.6e}")
    print(f"L2 error tau_y = {L2_error_tau_y:.6e}")
    
    return (w, x, y, L2_error_w, L2_error_tau_x, L2_error_tau_y, solve_time, 
            P_exact, tau_x, tau_y, tau_x_exact, tau_y_exact)

def plot_surfaces(w, P_exact, x, y, Nx, Ny):
    """Create surface plots for both w and P_exact solutions"""
    # Get interior grid points
    xi = x[1:-1]
    yi = y[1:-1]
    Ny_interior, Nx_interior = len(yi), len(xi)
    
    # Reshape 1D arrays back to 2D for plotting
    w_2D = w.reshape((Ny_interior, Nx_interior))
    P_exact_2D = P_exact.reshape((Ny_interior, Nx_interior))
    
    # Create meshgrid for plotting
    Xi, Yi = np.meshgrid(xi, yi, indexing='xy')
    
    # Create subplots
    fig = plt.figure(figsize=(15, 5))
    
    # Plot computed solution w
    ax1 = fig.add_subplot(131, projection='3d')
    surf1 = ax1.plot_surface(Xi, Yi, w_2D, cmap='viridis', alpha=0.9)
    ax1.set_title('Computed Solution w')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('w')
    
    # Plot exact solution P_exact
    ax2 = fig.add_subplot(132, projection='3d')
    surf2 = ax2.plot_surface(Xi, Yi, P_exact_2D, cmap='viridis', alpha=0.9)
    ax2.set_title('Exact Solution')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('P_exact')
    
    # Plot error
    ax3 = fig.add_subplot(133, projection='3d')
    error_2D = w_2D - P_exact_2D
    surf3 = ax3.plot_surface(Xi, Yi, error_2D, cmap='coolwarm', alpha=0.9)
    ax3.set_title('Error (w - P_exact)')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_zlabel('Error')
    
    plt.tight_layout()
    plt.show()

def plot_tau_surfaces(tau_x, tau_y, tau_x_exact, tau_y_exact, x, y):
    """Plot tau_x and tau_y solutions and their exact counterparts"""
    xo = x[:]
    yo = y[:]
    Nx = len(x) - 1
    Ny = len(y) - 1
    
    # Reshape tau arrays for plotting
    tau_x_2D = tau_x.reshape((Ny, Nx+1))        # shape (Ny, Nx+1)
    tau_y_2D = tau_y.reshape((Nx, Ny+1))        # shape (Nx, Ny+1)
    
    # Create figure with 2x3 subplots
    fig = plt.figure(figsize=(18, 12))
    
    # --- TAU_X PLOTS ---
    # For tau_x: all x points, y-midpoints (cell centers in y-direction)
    y_mid = (yo[:-1] + yo[1:]) / 2  # midpoints between y nodes
    Xi_x, Yi_x = np.meshgrid(xo, y_mid, indexing='xy')  # shape (Ny, Nx+1)
    
    # Plot computed tau_x
    ax1 = fig.add_subplot(231, projection='3d')
    surf1 = ax1.plot_surface(Xi_x, Yi_x, tau_x_2D, cmap='plasma', alpha=0.9)
    ax1.set_title('Computed τₓ')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('τₓ')
    
    # Plot exact tau_x
    ax2 = fig.add_subplot(232, projection='3d')
    surf2 = ax2.plot_surface(Xi_x, Yi_x, tau_x_exact, cmap='plasma', alpha=0.9)
    ax2.set_title('Exact τₓ')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('τₓ exact')
    
    # Plot tau_x error
    ax3 = fig.add_subplot(233, projection='3d')
    error_tau_x = tau_x_2D - tau_x_exact
    surf3 = ax3.plot_surface(Xi_x, Yi_x, error_tau_x, cmap='coolwarm', alpha=0.9)
    ax3.set_title('Error τₓ (computed - exact)')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_zlabel('Error τₓ')
    
    # --- TAU_Y PLOTS ---
    # For tau_y: x-midpoints (cell centers in x-direction), all y points
    x_mid = (xo[:-1] + xo[1:]) / 2  # midpoints between x nodes
    Xi_y, Yi_y = np.meshgrid(x_mid, yo, indexing='ij')  # shape (Nx, Ny+1) - ij for upward counting
    
    # Plot computed tau_y
    ax4 = fig.add_subplot(234, projection='3d')
    surf4 = ax4.plot_surface(Xi_y, Yi_y, tau_y_2D, cmap='viridis', alpha=0.9)
    ax4.set_title('Computed τᵧ')
    ax4.set_xlabel('x')
    ax4.set_ylabel('y')
    ax4.set_zlabel('τᵧ')
    
    # Plot exact tau_y
    ax5 = fig.add_subplot(235, projection='3d')
    surf5 = ax5.plot_surface(Xi_y, Yi_y, tau_y_exact, cmap='viridis', alpha=0.9)
    ax5.set_title('Exact τᵧ')
    ax5.set_xlabel('x')
    ax5.set_ylabel('y')
    ax5.set_zlabel('τᵧ exact')
    
    # Plot tau_y error
    ax6 = fig.add_subplot(236, projection='3d')
    error_tau_y = tau_y_2D - tau_y_exact
    surf6 = ax6.plot_surface(Xi_y, Yi_y, error_tau_y, cmap='coolwarm', alpha=0.9)
    ax6.set_title('Error τᵧ (computed - exact)')
    ax6.set_xlabel('x')
    ax6.set_ylabel('y')
    ax6.set_zlabel('Error τᵧ')
    
    plt.tight_layout()
    plt.show()

if __name__=="__main__":
    # Parameters
    Nx, Ny = 16, 16
    Lx, Ly = 1, 1
    
    print(f"{'='*80}")
    print(f"LEAST-SQUARES FINITE ELEMENT SOLVER")
    print(f"{'='*80}")
    
    try:
        result = solve(Nx, Ny, Lx, Ly)
        
        w, x, y, L2_error_w, L2_error_tau_x, L2_error_tau_y, solve_time, P_exact, tau_x, tau_y, tau_x_exact, tau_y_exact = result
        
        print(f"\nDisplaying solution plots...")
        
        # Plot pressure w
        plot_surfaces(w, P_exact, x, y, Nx, Ny)
        
        # Plot tau_x and tau_y
        plot_tau_surfaces(tau_x, tau_y, tau_x_exact, tau_y_exact, x, y)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n{'='*80}")
    print("Analysis complete.")
    print(f"{'='*80}")
