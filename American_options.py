import numpy as np
import matplotlib.pyplot as plt
from math import erf, sqrt, log, exp


def bsexact(sigma, r, q, K, T, S, option_type="call"):
    """
    European Black–Scholes price with continuous dividend yield q.
    Works for both call and put options.
    """
    if T <= 0:
        return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)

    if S <= 0:
        return 0.0 if option_type == "call" else K * np.exp(-r * T)

    d1 = (np.log(S/K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    # Normal CDF via erf
    N = lambda x: 0.5 * (1 + erf(x / np.sqrt(2)))

    if option_type == "call":
        return S * np.exp(-q * T) * N(d1) - K * np.exp(-r * T) * N(d2)
    else:
        return K * np.exp(-r * T) * N(-d2) - S * np.exp(-q * T) * N(-d1)

# Payoff function
def payoff(S, option_type="put"):
    if option_type == "put":
        return np.maximum(K-S, 0)
    else:
        return np.maximum(S-K, 0)

def thomas_solve(l, d, u, rhs):
    # Solve tridiagonal system Ax = rhs
    n = len(d)

    # forward sweep
    c = np.zeros(n-1)
    r = rhs.copy()
    dd = d.copy()

    c[0] = u[0] / dd[0]
    r[0] = r[0] / dd[0]
    for i in range(1, n-1):
        denom = dd[i] - l[i-1] * c[i-1]
        c[i] = u[i] / denom
        r[i] = (r[i] - l[i-1]*r[i-1]) / denom

    r[n-1] = (r[n-1] - l[n-2]*r[n-2]) / (dd[n-1] - l[n-2]*c[n-2])

    # back substitution
    x = np.zeros(n)
    x[-1] = r[-1]
    for i in range(n-2, -1, -1):
        x[i] = r[i] - c[i]*x[i+1]

    return x


def operator_split(LHS_mat, RHS_mat, lam, v, bound, option_type):
    # extract tri-diagonal parts
    l = np.diag(LHS_mat, k=-1)
    d = np.diag(LHS_mat)
    u = np.diag(LHS_mat, k=1)

    # interior values only (1 .. N_s-2)
    v_interior = v[1:-1].copy()

    for n in range(N_t-1, -1, -1):
        tau = T - n*dt  # time remaining

        # --- boundary conditions at this time level ---
        if option_type == 'put':
            left_bc_val  = K       # put ~ K near S=0
            right_bc_val = 0.0     # put ~ 0 at large S
        else:
            left_bc_val  = 0.0
            right_bc_val = 4*K

        # --- PDE (linear) step ---
        rhs = RHS_mat @ v_interior + dt * lam
        rhs[0]  += (1 - theta)*dt * bound[0]  * left_bc_val
        rhs[-1] += (1 - theta)*dt * bound[-1] * right_bc_val

        v_tilde = thomas_solve(l, d, u, rhs)

        # --- Projection / LCP step ---
        # continuation candidate
        v_cont = v_tilde - dt * lam

        # intrinsic payoff at these nodes (American exercise condition)
        payoff_interior = payoff(S[1:-1], option_type=option_type)

        exercise_mask = v_cont < payoff_interior

        v_new  = np.empty_like(v_interior)
        lam_new = np.empty_like(lam)

        # continuation region: keep continuation value, lambda = 0
        v_new[~exercise_mask]   = v_cont[~exercise_mask]
        lam_new[~exercise_mask] = 0.0

        # exercise region: set to payoff, update lambda
        v_new[exercise_mask] = payoff_interior[exercise_mask]
        lam_new[exercise_mask] = (payoff_interior[exercise_mask] - v_cont[exercise_mask]) / dt
        lam_new = np.maximum(lam_new, 0.0)

        # roll to next (earlier) time layer
        v_interior = v_new
        lam        = lam_new

    # rebuild full vector at t=0 using consistent boundary limits
    v0_full = np.zeros_like(v)

    if option_type == 'put':
        v0_full[0]      = left_bc_val
        v0_full[1:-1]   = v_interior
        # zero-slope at high S for puts
        v0_full[-1]     = right_bc_val
    else:
        v0_full[0]      = left_bc_val
        v0_full[1:-1]   = v_interior
        # high-S asymptotic for calls at t=0 (tau = T)
        v0_full[-1]     = right_bc_val

    return v0_full


def PSOR_solve(M, R, v_terminal, bound, option_type,
               omega=1.1, tol=1e-8, max_iter=10000):
    """
    PSOR to solve the American LCP backwards in time
    M v^n >= rhs
    v^n  >= payoff
    (M v^n - rhs)_i * (v^n_i - payoff_i) = 0

    This version mostly matches your original, but:
    - we align boundary conditions with the American put
    - we make sure rhs includes boundary terms each step
    """

    # ### CHANGED: boundary
    if option_type == 'put':
        v_low_fixed  = K       # put ~ K near S=0
        v_high_fixed = 0.0     # put ~ 0 at large S
    else:
        v_low_fixed  = 0.0
        v_high_fixed = S_max - K

    v_next_full = v_terminal.copy()
    v_next_interior = v_next_full[1:-1]  # shape (N_s-2,)

    d_M   = np.diag(M)
    l_M   = np.diag(M, k=-1)
    u_M   = np.diag(M, k=1)

    # Time stepping backward
    for n in range(N_t-1, -1, -1):

        rhs = R @ v_next_interior

        # Boundary contributions consistent with Crank–Nicolson split
        rhs[0]  += (1 - theta)*dt * bound[0]  * v_low_fixed
        rhs[-1] += (1 - theta)*dt * bound[-1] * v_high_fixed

        payoff_interior = payoff(S[1:-1], option_type=option_type)

        # PSOR iterations
        v_guess = v_next_interior.copy()
        for it in range(max_iter):
            max_err = 0.0
            for i in range(len(v_guess)):
                numer = rhs[i]
                if i > 0:
                    numer -= l_M[i-1] * v_guess[i-1]
                if i < len(v_guess)-1:
                    numer -= u_M[i] * v_guess[i+1]

                v_i_old = v_guess[i]
                v_i_new = (1 - omega)*v_i_old + (omega/d_M[i]) * numer

                # project American constraint
                if v_i_new < payoff_interior[i]:
                    v_i_new = payoff_interior[i]

                diff = abs(v_i_new - v_i_old)
                if diff > max_err:
                    max_err = diff

                v_guess[i] = v_i_new

            if max_err < tol:
                break

        v_curr_interior = v_guess

        # rebuild full vector at this time layer
        v_curr_full = np.zeros_like(v_next_full)
        v_curr_full[0]     = v_low_fixed
        v_curr_full[-1]    = v_high_fixed
        v_curr_full[1:-1]  = v_curr_interior

        # roll back one step
        v_next_interior = v_curr_interior
        v_next_full     = v_curr_full

    return v_next_full


def solver(method='split', option_type='put'):
    # Interior stock prices
    Si = S[1:-1]

    # Finite-difference coeffs for A (Black–Scholes operator)
    # ∂v/∂t + 0.5 σ^2 S^2 v_SS + r S v_S - r v = 0
    lower = 0.5 * sigma**2 * Si**2 / dS**2 - ((r-dividend) * Si) / (2 * dS)
    diag  = -(sigma**2 * Si**2) / dS**2 - (r-dividend)
    upper = 0.5 * sigma**2 * Si**2 / dS**2 + ((r-dividend) * Si) / (2 * dS)

    # Tridiagonal matrix A
    A = (np.diag(diag) + np.diag(lower[1:], k=-1) + np.diag(upper[:-1], k=1))

    # Boundary coeffs for RHS adjustment
    bound = np.zeros(N_s-2)
    bound[0]  = lower[0]
    bound[-1] = upper[-1]

    # Terminal payoff at T
    v_T = payoff(S, option_type=option_type)

    # Time-stepping matrices for Crank–Nicolson (theta=0.5)
    M = np.eye(N_s-2) - theta*dt*A      # left side
    R_mat = np.eye(N_s-2) + (1-theta)*dt*A  # right side

    if method == "split":
        lam0 = np.zeros(N_s-2)
        return operator_split(LHS_mat=M, RHS_mat=R_mat, lam=lam0, v=v_T, bound=bound, option_type=option_type)
    else:
        return PSOR_solve(M=M, R=R_mat, v_terminal=v_T, bound=bound, option_type=option_type, omega=1.5, tol=1e-8, max_iter=20000)


if __name__ == "__main__":
    r = 0.25
    dividend = 0
    sigma = 0.6
    theta = 1/2  # Crank–Nicolson
    option_type = "call"

    K = 10.0
    T = 1
    N_t = 200       
    N_s = 200

    # stock price grid
    S_max = 10 * K    # paper uses cE = 50 when K=10
    S = np.linspace(0, S_max, N_s)
    dS = S[1] - S[0]

    # time grid
    t_vec = np.linspace(0, T, N_t)
    dt = t_vec[1] - t_vec[0]

    # Solve using operator splitting
    v_split = solver(method='split', option_type=option_type)

    # Solve using PSOR
    v_PSOR = solver(method="PSOR", option_type=option_type)

    # European reference (should lie below American put)
    v_euro = np.array([bsexact(sigma=sigma, r=r, q=dividend, K=K, T=T, S=s, option_type=option_type) for s in S])

    plt.figure(1, figsize=(10,8))
    plt.plot(S, v_split, label='Split (Ikonen–Toivanen)')
    plt.plot(S, v_PSOR, '--', label='PSOR')
    if option_type=='put':
        plt.plot(S, np.maximum(0, K-S), linestyle='--', linewidth=0.7)
    else:
        plt.plot(S, np.maximum(0, S-K), linestyle='--', linewidth=0.7)
    plt.plot(S, v_euro, ':', label="European (BS)")
    plt.axvline(K, color='k', linestyle='--', linewidth=0.7, label='K')
    plt.xlabel("Underlying price S")
    plt.ylabel("Option value at t=0")
    plt.title("American put pricing")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()