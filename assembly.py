import numpy as np
from scipy.sparse import diags, block_diag, bmat, hstack, vstack, coo_matrix, csr_matrix


def build_Ax(Nx, Ny, hx, hy):
    """
    Assemble A_x ∈ R[((Nx+1)*Ny)×((Nx+1)*Ny)] as block-diagonal,
    with each block = tri-diagonal of size (Nx+1)×(Nx+1):
        [1, -1,  0, ...         ] * (hy/hx) 
        [-1, 2, -1, 0, ...      ] * (hy/hx)
        [ 0, -1, 2, -1, 0, ...  ] * (hy/hx)
        [...                    ]
        [ 0,   ...,    -1, 2, -1] * (hy/hx)
        [ 0,   ...,        -1, 1] * (hy/hx) 
    """
    # 1) Build the single (Nx+1)×(Nx+1) block
    # Main diagonal: 2 for interior, 1 at the two boundary nodes
    main_diag = 2 * (hy / hx) * np.ones(Nx+1)
    main_diag[0] = 1 * (hy / hx)
    main_diag[-1] = 1 * (hy / hx)
    # Off-diagonals: -1 for neighbors
    off_diag = -1 * (hy / hx) * np.ones(Nx)

    # Tri-diagonal sparse block
    Ax_block = diags(
        diagonals=[main_diag, off_diag, off_diag],
        offsets=[0, 1, -1],
        shape=(Nx+1, Nx+1),
        format='csr'
    )

    # 2) Replicate block Ny times on block diagonal
    Ax = block_diag([Ax_block] * Ny, format='csr')

    # 3) Add regularization to ensure positive definiteness
    n_total = (Nx + 1) * Ny
    eps = 1e-15
    regularization = eps * diags(np.ones(n_total), format='csr')
    Ax = Ax + regularization
    
    return Ax


def build_Ay(Nx, Ny, hx, hy):
    """
    Assemble A_y ∈ R[(Nx*(Ny+1))×(Nx*(Ny+1))] as block-diagonal,
    with each block = tri-diagonal of size (Ny+1)×(Ny+1):
        [1, -1,  0, ...         ] * (hx/hy) 
        [-1, 2, -1, 0, ...      ] * (hx/hy)
        [ 0, -1, 2, -1, 0, ...  ] * (hx/hy)
        [...                    ]
        [ 0,   ...,    -1, 2, -1] * (hx/hy)
        [ 0,   ...,        -1, 1] * (hx/hy) 
    """
    # 1) Build the single (Ny+1)×(Ny+1) block
    # Main diagonal: 2 for interior, 1 at the two boundary nodes
    main_diag = 2 * (hx / hy) * np.ones(Ny+1)
    main_diag[0] = 1 * (hx / hy)
    main_diag[-1] = 1 * (hx / hy)
    # Off-diagonals: -1 for neighbors
    off_diag = -1 * (hx / hy) * np.ones(Ny)

    # Tri-diagonal sparse block
    Ay_block = diags(
        diagonals=[main_diag, off_diag, off_diag],
        offsets=[0, 1, -1],
        shape=(Ny+1, Ny+1),
        format='csr'
    )

    # 2) Replicate block Nx times on block diagonal
    Ay = block_diag([Ay_block] * Nx, format='csr')

    # 3) Add regularization to ensure positive definiteness
    n_total = Nx * (Ny + 1)
    eps = 1e-15
    regularization = eps * diags(np.ones(n_total), format='csr')
    Ay = Ay + regularization
    
    return Ay


def build_Axy(Nx, Ny):
    """
    Assemble the global A^{x,y} matrix for given Nx, Ny.
    Returns a numpy array of shape (Ny*(Nx+1), Nx*(Ny+1)).
    """
    # Initialize global matrix
    Axy = np.zeros((Ny * (Nx + 1), Nx * (Ny + 1)), dtype=float)
    
    for j in range(Ny): # j=0..Ny-1 for each row block
        for m in range(Nx): # m=0..Nx-1 for each column block
            # Offsets for this block
            row_offset = j * (Nx + 1)
            col_offset = m * (Ny + 1)
            
            # Local 2×2 pattern at position (m, j) within the block
            Axy[row_offset + m,     col_offset + j    ] +=  1
            Axy[row_offset + m,     col_offset + j + 1] += -1
            Axy[row_offset + m + 1, col_offset + j    ] += -1
            Axy[row_offset + m + 1, col_offset + j + 1] +=  1

    return Axy


def build_Bx(Nx, Ny, hx, hy):
    """
    Assemble B_x ∈ R[((Nx+1)*Ny)×((Nx+1)*Ny)] as block-diagonal,
    with each block = tri-diagonal of size (Nx+1)×(Nx+1):
        [2, 1,  0, ...         ] * (hx*hy)/6
        [1, 4, 1, 0, ...       ] * (hx*hy)/6
        [ 0, 1, 4, 1, 0, ...   ] * (hx*hy)/6
        [...                   ]
        [ 0,   ...,     1, 4, 1] * (hx*hy)/6
        [ 0,   ...,        1, 2] * (hx*hy)/6
    """
    # 1) Build the single (Nx+1)×(Nx+1) block
    # Main diagonal: 4 for interior, 2 at the two boundary nodes
    main_diag = (hx * hy) * np.ones(Nx+1)
    main_diag[0] = (1/2) * (hx * hy)
    main_diag[-1] = (1/2) * (hx * hy)
    # Off-diagonals: 1 for neighbors
    off_diag = 0.0 * np.ones(Nx)

    # Tri-diagonal sparse block
    Bx_block = diags(
        diagonals=[main_diag, off_diag, off_diag],
        offsets=[0, 1, -1],
        shape=(Nx+1, Nx+1),
        format='csr'
    )

    # 2) Replicate block Ny times on block diagonal
    Bx = block_diag([Bx_block] * Ny, format='csr')

    # 3) Add regularization to ensure positive definiteness
    n_total = (Nx + 1) * Ny
    eps = 1e-15
    regularization = eps * diags(np.ones(n_total), format='csr')
    Bx = Bx + regularization

    return Bx


def build_By(Nx, Ny, hx, hy):
    """
    Assemble B_y ∈ R[(Nx*(Ny+1))×(Nx*(Ny+1))] as block-diagonal,
    with each block = tri-diagonal of size (Ny+1)×(Ny+1):
        [2, 1,  0, ...         ] * (hx*hy)/6
        [1, 4, 1, 0, ...       ] * (hx*hy)/6
        [ 0, 1, 4, 1, 0, ...   ] * (hx*hy)/6
        [...                   ]
        [ 0,   ...,     1, 4, 1] * (hx*hy)/6
        [ 0,   ...,        1, 2] * (hx*hy)/6
    """
    # 1) Build the single (Ny+1)×(Ny+1) block
    # Main diagonal: 4 for interior, 2 at the two boundary nodes
    main_diag = (hx * hy) * np.ones(Ny+1)
    main_diag[0] = (1/2) * (hx * hy)
    main_diag[-1] = (1/2) * (hx * hy)
    # Off-diagonals: 1 for neighbors
    off_diag = 0.0 * np.ones(Ny)

    # Tri-diagonal sparse block
    By_block = diags(
        diagonals=[main_diag, off_diag, off_diag],
        offsets=[0, 1, -1],
        shape=(Ny+1, Ny+1),
        format='csr'
    )

    # 2) Replicate block Nx times on block diagonal
    By = block_diag([By_block] * Nx, format='csr')

    # 3) Add regularization to ensure positive definiteness
    n_total = Nx * (Ny + 1)
    eps = 1e-15
    regularization = eps * diags(np.ones(n_total), format='csr')
    By = By + regularization

    return By


def build_Bxw(Nx, Ny, hy, kx_func, x, y):
    """
    Assemble B^{x,w} ∈ R[((Nx-1)*(Ny-1)) × ((Nx+1)*Ny)]
    using pre-allocated COO arrays for speed.
    Block bi-diagonal in j (rows), with tri-diagonal blocks in i.
    
    """
    # max 3 nnz in block j  +  3 nnz in block j+1  per (i,j)
    max_nnz   = 6 * (Nx-1) * (Ny-1)

    rows = np.empty(max_nnz, dtype=int)
    cols = np.empty(max_nnz, dtype=int)
    vals = np.empty(max_nnz, dtype=float)
    p = 0

    x_mids = 0.5*(x[:-1] + x[1:])
    y_mids = 0.5*(y[:-1] + y[1:])

    n_cells_x = Nx - 1
    n_taux_x  = Nx + 1 

    for j in range(1, Ny):  # j=1..Ny-1 for interior cells
        for i in range(1, Nx):  # i=1..Nx-1 for interior cells
            row_idx = (i-1) + (j-1) * n_cells_x
            
            # Sample kx at the four corners of the cell
            k00 = kx_func(x_mids[i-1], y_mids[j-1])
            k10 = kx_func(x_mids[i],   y_mids[j-1])
            k01 = kx_func(x_mids[i-1], y_mids[j])
            k11 = kx_func(x_mids[i],   y_mids[j])
            
            # —— block at n = j ——
            base0 = (j-1)*n_taux_x

            # left neighbor (m = i-1)
            rows[p] = row_idx
            cols[p] = base0 + (i-1)
            vals[p] = hy * k00 / 4
            p += 1

            # center (m = i)        
            rows[p] = row_idx
            cols[p] = base0 + i
            vals[p] = hy * (k00 - k10) / 4
            p += 1

            # right neighbor (m = i+1)  
            rows[p] = row_idx
            cols[p] = base0 + (i+1)
            vals[p] = -hy * k10 / 4
            p += 1

            # —— block at n = j+1 ——
            if j < Ny:
                base1 = j*n_taux_x

                # left neighbor (m = i-1)  
                rows[p] = row_idx
                cols[p] = base1 + (i-1)
                vals[p] = hy * k01 / 4
                p += 1

                # center (m = i)
                rows[p] = row_idx
                cols[p] = base1 + i
                vals[p] = hy * (k01 - k11) / 4
                p += 1

                # right neighbor (m = i+1)
                rows[p] = row_idx
                cols[p] = base1 + (i+1)
                vals[p] = -hy * k11 / 4
                p += 1
   
    # trim and assemble
    rows = rows[:p]
    cols = cols[:p]
    vals = vals[:p]
    Bxw = coo_matrix((vals, (rows, cols)),
                     shape=((Nx-1)*(Ny-1), (Nx+1)*Ny)).tocsr()
    return Bxw


def build_Byw(Nx, Ny, hx, ky_func, x, y):
    """
    Assemble B^{y,w} ∈ R[((Nx-1)*(Ny-1)) × ((Nx+1)*Ny)]
    using pre-allocated COO arrays for speed.
    Block bi-diagonal in j (rows), with tri-diagonal blocks in i.
    
    """
    # max 3 nnz in block j  +  3 nnz in block j+1  per (i,j) + 3 nnz in block j-1
    max_nnz   = 9 * (Nx-1) * (Ny-1)

    rows = np.empty(max_nnz, dtype=int)
    cols = np.empty(max_nnz, dtype=int)
    vals = np.empty(max_nnz, dtype=float)
    p = 0

    x_mids = 0.5*(x[:-1] + x[1:])
    y_mids = 0.5*(y[:-1] + y[1:])

    n_cells_x = Nx - 1
    n_taux_x  = Nx

    for j in range(1, Ny):  # j=1..Ny-1 for interior cells
        for i in range(1, Nx):  # i=1..Nx-1 for interior cells
            row_idx = (i-1) + (j-1) * n_cells_x
            
            # Sample kx at the four corners of the cell
            k00 = ky_func(x_mids[i-1], y_mids[j-1])
            k10 = ky_func(x_mids[i],   y_mids[j-1])
            k01 = ky_func(x_mids[i-1], y_mids[j])
            k11 = ky_func(x_mids[i],   y_mids[j])
            
            # —— block at n = j ——
            base0 = (j-1)*n_taux_x

            # center (m = i)        
            rows[p] = row_idx
            cols[p] = base0 + i - 1
            vals[p] = hx * (k00 - k01) / 4
            p += 1

            # right neighbor (m = i+1)  
            rows[p] = row_idx
            cols[p] = base0 + (i+1) - 1
            vals[p] = hx * (k10 - k11) / 4
            p += 1

            # —— block at n = j+1 ——
            if j < Ny:
                base1 = j*n_taux_x

                # center (m = i)
                rows[p] = row_idx
                cols[p] = base1 + i - 1
                vals[p] = -hx * k01 / 4
                p += 1

                # right neighbor (m = i+1)
                rows[p] = row_idx
                cols[p] = base1 + (i+1) - 1
                vals[p] = -hx * k11 / 4
                p += 1

            # —— block at n = j-1 ——
            if j > 1:
                base2 = (j-2)*n_taux_x

                # center (m = i)
                rows[p] = row_idx
                cols[p] = base2 + i - 1
                vals[p] = hx * k00 / 4
                p += 1

                # right neighbor (m = i+1)
                rows[p] = row_idx
                cols[p] = base2 + (i+1) - 1
                vals[p] = hx * k10 / 4
                p += 1
            
    # trim and assemble
    rows = rows[:p]
    cols = cols[:p]
    vals = vals[:p]
    Byw = coo_matrix((vals, (rows, cols)),
                     shape=((Nx-1)*(Ny-1), (Nx)*(Ny+1))).tocsr()
    return Byw


def build_Axw(Nx, Ny, hx, hy, kx_func, x, y):
    """
    Assemble A^{x,w} ∈ R[((Nx-1)*(Ny-1)) × ((Nx-1)*(Ny-1))]
    using pre‑allocated COO arrays for speed.
    Block tri-diagonal in j with tri-diagonal blocks in i
    """
    # Estimate max nonzeros: up to 9 per (i,j) cell (main + 4 neighbors + 4 cross-coupling terms)
    max_nnz = 9 * (Nx-1) * (Ny-1)

    rows = np.empty(max_nnz, dtype=int)
    cols = np.empty(max_nnz, dtype=int)
    vals = np.empty(max_nnz, dtype=float)
    p = 0

    # Precompute x and y midpoints
    x_mids = 0.5 * (x[:-1] + x[1:])  # Nx midpoints
    y_mids = 0.5 * (y[:-1] + y[1:])  # Ny midpoints
    
    n_cells_x = Nx - 1  # number of cells in x-direction

    for j in range(1, Ny):  # j=1..Ny-1 for interior cells
        for i in range(1, Nx):  # i=1..Nx-1 for interior cells
            row_idx = (i-1) + (j-1) * n_cells_x
            
            # Sample kx at the four corners of the cell
            k00 = kx_func(x_mids[i-1], y_mids[j-1])
            k10 = kx_func(x_mids[i],   y_mids[j-1])
            k01 = kx_func(x_mids[i-1], y_mids[j])
            k11 = kx_func(x_mids[i],   y_mids[j])

            # —— block at n = j ——
            base0 = (j-1)*n_cells_x

            # left neighbor (m = i-1)
            if i > 1:  
                rows[p] = row_idx
                cols[p] = base0 + (i-2)  
                vals[p] = -(hy/(3*hx)) * (k00**2 + k01**2)
                p += 1

            # center (m = i)        
            rows[p] = row_idx
            cols[p] = base0 + (i-1)  
            vals[p] = (hy/hx) * (k00**2 + k10**2 + k01**2 + k11**2) / 3
            p += 1

            # right neighbor (m = i+1)  
            if i < Nx-1:  
                rows[p] = row_idx
                cols[p] = base0 + i  
                vals[p] = -(hy/(3*hx)) * (k10**2 + k11**2)
                p += 1

            # —— block at n = j+1 ——
            if j < Ny-1:  
                base1 = j*n_cells_x

                # left neighbor (m = i-1)  
                if i > 1:  
                    rows[p] = row_idx
                    cols[p] = base1 + (i-2)  
                    vals[p] = -(hy/(6*hx)) * k01**2
                    p += 1

                # center (m = i)
                rows[p] = row_idx
                cols[p] = base1 + (i-1)  
                vals[p] = (hy/(6*hx)) * (k01**2 + k11**2)
                p += 1

                # right neighbor (m = i+1)
                if i < Nx-1:  
                    rows[p] = row_idx
                    cols[p] = base1 + i  
                    vals[p] = -(hy/(6*hx)) * k11**2
                    p += 1

            # —— block at n = j-1 ——
            if j > 1:
                base2 = (j-2)*n_cells_x

                # left neighbor (m = i-1)  
                if i > 1:  
                    rows[p] = row_idx
                    cols[p] = base2 + (i-2)  
                    vals[p] = -(hy/(6*hx)) * k00**2
                    p += 1

                # center (m = i)
                rows[p] = row_idx
                cols[p] = base2 + (i-1)  
                vals[p] = (hy/(6*hx)) * (k00**2 + k10**2)
                p += 1

                # right neighbor (m = i+1)
                if i < Nx-1:  
                    rows[p] = row_idx
                    cols[p] = base2 + i
                    vals[p] = -(hy/(6*hx)) * k10**2
                    p += 1

    # Trim and build
    rows = rows[:p]
    cols = cols[:p]
    vals = vals[:p]

    Axw = coo_matrix((vals, (rows, cols)),
                     shape=((Nx-1)*(Ny-1), (Nx-1)*(Ny-1))).tocsr()

    return Axw


def build_Ayw(Nx, Ny, hx, hy, ky_func, x, y):
    """
    Assemble A^{y,w} ∈ R[((Ny-1)*(Nx-1)) × ((Ny-1)*(Nx-1))]
    using pre‑allocated COO arrays for speed.
    Block tri-diagonal in i with tri-diagonal blocks in j
    """
    # Estimate max nonzeros: up to 9 per (i,j) cell (main + 4 neighbors + 4 cross-coupling terms)
    max_nnz = 9 * (Nx-1) * (Ny-1)

    rows = np.empty(max_nnz, dtype=int)
    cols = np.empty(max_nnz, dtype=int)
    vals = np.empty(max_nnz, dtype=float)
    p = 0

    # Precompute x and y midpoints
    x_mids = 0.5 * (x[:-1] + x[1:])  # Nx midpoints
    y_mids = 0.5 * (y[:-1] + y[1:])  # Ny midpoints
    
    n_cells_x = Nx - 1  # number of cells in x-direction

    for j in range(1, Ny):  # j=1..Ny-1 for interior cells
        for i in range(1, Nx):  # i=1..Nx-1 for interior cells
            row_idx = (i-1) + (j-1) * n_cells_x
            
            # Sample kx at the four corners of the cell
            k00 = ky_func(x_mids[i-1], y_mids[j-1])
            k10 = ky_func(x_mids[i],   y_mids[j-1])
            k01 = ky_func(x_mids[i-1], y_mids[j])
            k11 = ky_func(x_mids[i],   y_mids[j])

            # —— block at n = j ——
            base0 = (j-1)*n_cells_x

            # left neighbor (m = i-1)
            if i > 1:  
                rows[p] = row_idx
                cols[p] = base0 + (i-2)  
                vals[p] = (hx/(6*hy)) * (k00**2 + k01**2)
                p += 1

            # center (m = i)        
            rows[p] = row_idx
            cols[p] = base0 + (i-1)  
            vals[p] = (hx/hy) * (k00**2 + k10**2 + k01**2 + k11**2) / 3
            p += 1

            # right neighbor (m = i+1)  
            if i < Nx-1:  
                rows[p] = row_idx
                cols[p] = base0 + i  
                vals[p] = (hx/(6*hy)) * (k10**2 + k11**2)
                p += 1

            # —— block at n = j+1 ——
            if j < Ny-1:  
                base1 = j*n_cells_x

                # left neighbor (m = i-1)  
                if i > 1:  
                    rows[p] = row_idx
                    cols[p] = base1 + (i-2)  
                    vals[p] = -(hx/(6*hy)) * k01**2
                    p += 1

                # center (m = i)
                rows[p] = row_idx
                cols[p] = base1 + (i-1)  
                vals[p] = -(hx/(3*hy)) * (k01**2 + k11**2)
                p += 1

                # right neighbor (m = i+1)
                if i < Nx-1:  
                    rows[p] = row_idx
                    cols[p] = base1 + i  
                    vals[p] = -(hx/(6*hy)) * k11**2
                    p += 1

            # —— block at n = j-1 ——
            if j > 1:
                base2 = (j-2)*n_cells_x

                # left neighbor (m = i-1)  
                if i > 1:  
                    rows[p] = row_idx
                    cols[p] = base2 + (i-2)  
                    vals[p] = -(hx/(6*hy)) * k00**2
                    p += 1

                # center (m = i)
                rows[p] = row_idx
                cols[p] = base2 + (i-1)  
                vals[p] = -(hx/(3*hy)) * (k00**2 + k10**2)
                p += 1

                # right neighbor (m = i+1)
                if i < Nx-1:  
                    rows[p] = row_idx
                    cols[p] = base2 + i
                    vals[p] = -(hx/(6*hy)) * k10**2
                    p += 1

    # Trim and build
    rows = rows[:p]
    cols = cols[:p]
    vals = vals[:p]
    
    Ayw = coo_matrix((vals, (rows, cols)),
                     shape=((Nx-1)*(Ny-1), (Nx-1)*(Ny-1))).tocsr()

    return Ayw


def assemble_A(Nx, Ny, hx, hy, x, y, kx_func, ky_func):
    
    Ax  = build_Ax(Nx, Ny, hx, hy)
    Bx  = build_Bx(Nx, Ny, hx, hy)
    Axy = build_Axy(Nx, Ny)
    Bxw = build_Bxw(Nx, Ny, hy, kx_func, x, y)
    Byw = build_Byw(Nx, Ny, hx, ky_func, x, y)
    Ay  = build_Ay(Nx, Ny, hx, hy)
    By  = build_By(Nx, Ny, hx, hy)
    Axw = build_Axw(Nx, Ny, hx, hy, kx_func, x, y)
    Ayw = build_Ayw(Nx, Ny, hx, hy, ky_func, x, y)

    # 1) Build each horizontal block‐row:
    top    = hstack([Ax + Bx,    Axy,      Bxw.T], format='csr')     # shape (n_tx, n_total)
    middle = hstack([Axy.T,      Ay + By,  Byw.T], format='csr')     # shape (n_ty, n_total)
    bottom = hstack([Bxw,        Byw,      Axw + Ayw], format='csr') # shape (n_w,   n_total)

    # 2) Stack vertically into the full A:
    A = vstack([top, middle, bottom], format='csr')           # shape (n_total, n_total)

    return A


def assemble_F(Nx, Ny, hx, hy, n_tx, n_ty, n_total, x, y, q1x, q1y, q2, kx_func, ky_func):
    F = np.zeros(n_total)

    # Precompute midpoints once
    x_mids = 0.5 * (x[:-1] + x[1:])       
    y_mids = 0.5 * (y[:-1] + y[1:])       
    
    # --- Assemble q1x - q2x ---
    for j in range(1, Ny+1):
        y_mid = y_mids[j-1]
        for i in range(Nx+1):
            idx_tx = i + (j-1)*(Nx+1)
            x_mid = x_mids[i-1] if i > 0 else x_mids[0]
            x_mid_p = x_mids[i] if i < Nx else x_mids[-1]
            
            if i == 0:
                # left boundary: 0.5 * hx * hy * q1x(x_1,y_mid)
                F[idx_tx] += 0.5 * hx * hy * q1x(x_mid, y_mid)
                # left boundary: −hy * q2(x_1,y_mid)
                F[idx_tx] += (-hy * q2(x_mid, y_mid))
            elif i == Nx:
                # right boundary: 0.5 * hx * hy * q1x(x_Nx,y_mid)
                F[idx_tx] += 0.5 * hx * hy * q1x(x_mid, y_mid)
                # right boundary: +hy * q2(x_Nx,y_mid)
                F[idx_tx] += (hy * q2(x_mid, y_mid))
            else:
                # interior: 0.5 * hx * hy * (q1x(x_i,y_mid) + q1x(x_{i+1},y_mid))
                F[idx_tx] += 0.5 * hx * hy * (q1x(x_mid, y_mid) + 
                                              q1x(x_mid_p, y_mid))
                # interior: hy*(q2(x_i,y_mid) - q2(x_{i+1},y_mid))
                F[idx_tx] += (hy * (q2(x_mid, y_mid) - 
                                   q2(x_mid_p, y_mid)))

    # --- Assemble q1y - q2y ---
    for i in range(1, Nx+1):
        x_mid = x_mids[i-1]
        for j in range(Ny+1):
            idx_ty = n_tx + (i-1)*(Ny+1) + j
            y_mid = y_mids[j-1] if j > 0 else y_mids[0]
            y_mid_p = y_mids[j] if j < Ny else y_mids[-1]
            
            if j == 0:                                                              
                # bottom boundary: 0.5 * hx * hy * q1y(x_mid,y_1)
                F[idx_ty] += 0.5 * hx * hy * q1y(x_mid, y_mid)
                # bottom boundary: −hx * q2(x_mid,y_1)
                F[idx_ty] += (-hx * q2(x_mid, y_mid))
            elif j == Ny:
                # top boundary: 0.5 * hx * hy * q1y(x_mid,y_Ny)
                F[idx_ty] += 0.5 * hx * hy * q1y(x_mid, y_mid)
                # top boundary:     +hx * q2(x_mid,y_Ny)
                F[idx_ty] += (hx * q2(x_mid, y_mid))
            else:
                # interior: 0.5 * hx * hy * (q1y(x_mid,y_j) + q1y(x_mid,y_{j+1}))
                F[idx_ty] += 0.5 * hx * hy * (q1y(x_mid, y_mid) +
                                              q1y(x_mid, y_mid_p))
                # interior: hx*(q2(x_mid,y_j) - q2(x_mid,y_{j+1}))
                F[idx_ty] += (hx * (q2(x_mid, y_mid) -
                                   q2(x_mid, y_mid_p)))

    # --- Assemble qw,x ---
    for j in range(1, Ny):
        y_mid = y_mids[j-1]    # (y_{j-1} + y_j)/2
        y_mid_p = y_mids[j]    # (y_j + y_{j+1})/2
        for i in range(1, Nx):
            idx_w = n_tx + n_ty + (i - 1) + (j - 1) * (Nx - 1)
            x_mid = x_mids[i-1]    # (x_{i-1} + x_i)/2
            x_mid_p = x_mids[i]    # (x_i + x_{i+1})/2
            
            # Compute qw,x
            F[idx_w] += 0.5 * hy * (
                kx_func(x_mid, y_mid) * q1x(x_mid, y_mid) -
                kx_func(x_mid_p, y_mid) * q1x(x_mid_p, y_mid) +
                kx_func(x_mid, y_mid_p) * q1x(x_mid, y_mid_p) -
                kx_func(x_mid_p, y_mid_p) * q1x(x_mid_p, y_mid_p))

    # --- Assemble qw,y ---
    for i in range(1, Nx):
        x_mid = x_mids[i-1]      # (x_{i-1} + x_i)/2
        x_mid_p = x_mids[i]      # (x_i + x_{i+1})/2
        for j in range(1, Ny):
            idx_w = n_tx + n_ty + (i - 1) + (j - 1) * (Nx - 1)
            y_mid = y_mids[j-1]    # (y_{j-1} + y_j)/2
            y_mid_p = y_mids[j]    # (y_j + y_{j+1})/2
            
            # Compute qw,y
            F[idx_w] += 0.5 * hx * (
                ky_func(x_mid, y_mid) * q1y(x_mid, y_mid) -
                ky_func(x_mid, y_mid_p) * q1y(x_mid, y_mid_p) +
                ky_func(x_mid_p, y_mid) * q1y(x_mid_p, y_mid) -
                ky_func(x_mid_p, y_mid_p) * q1y(x_mid_p, y_mid_p))

    return F