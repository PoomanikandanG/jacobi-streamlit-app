import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Jacobi Method Visualizer", layout="wide")

st.title("Jacobi Method Visualizer")
st.write("""
The Jacobi Method is an iterative algorithm used to solve systems of linear equations **Ax = b**.  
It starts with an initial guess and improves the solution step-by-step.  

It works best when the matrix is **diagonally dominant**.
""")

# -------------------
# User Inputs
# -------------------
n = st.number_input("Number of variables", min_value=2, max_value=5, value=3)

st.subheader("Matrix A input (row by row, space-separated)")
A = []
for i in range(n):
    row = st.text_input(f"Row {i+1}", "0 " * n)
    A.append(list(map(float, row.strip().split())))

b_input = st.text_input("Vector b (space-separated)", "0 " * n)
b = list(map(float, b_input.strip().split()))

tolerance = st.number_input("Error tolerance", min_value=1e-6, max_value=0.01, value=0.0001, step=0.0001, format="%.6f")
max_iterations = st.number_input("Maximum iterations", min_value=1, max_value=1000, value=100)

# -------------------
# Diagonal Dominance Check
# -------------------
def is_diagonally_dominant(A):
    for i in range(len(A)):
        if abs(A[i][i]) < sum(abs(A[i][j]) for j in range(len(A)) if j != i):
            return False
    return True

if not is_diagonally_dominant(A):
    st.warning("⚠️ Warning: The matrix is not diagonally dominant. Jacobi may not converge.")

# -------------------
# Jacobi Function (auto convergence)
# -------------------
def jacobi(A, b, tol=1e-4, max_iter=100):
    n = len(A)
    x = np.zeros(n)
    steps = []
    errors = []

    for k in range(max_iter):
        x_new = np.zeros(n)
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i][i]
        steps.append(x_new.copy())
        error = np.linalg.norm(x_new - x)
        errors.append(error)
        x = x_new.copy()
        if error < tol:
            break
    return x, errors, steps

# -------------------
# Solve Button
# -------------------
if st.button("Solve"):
    solution, errors, steps = jacobi(A, b, tol=tolerance, max_iter=max_iterations)
    
    st.subheader("Jacobi Solution")
    st.write(np.round(solution, 4))

    # Exact solution for comparison
    np_solution = np.linalg.solve(A, b)
    st.subheader("Exact solution (NumPy)")
    st.write(np.round(np_solution, 4))

    # -------------------
    # Iteration Table
    # -------------------
    st.subheader("Iteration Steps")
    for i, step in enumerate(steps):
        st.write(f"Iteration {i+1}: {np.round(step, 4)}")

    # -------------------
    # Error Convergence Plot
    # -------------------
    st.subheader("Error Convergence")
    fig, ax = plt.subplots()
    ax.plot(range(1, len(errors)+1), errors, marker='o', color='blue')
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error (||x_new - x||)")
    ax.set_title("Jacobi Method Error Convergence")
    ax.grid(True)
    st.pyplot(fig)

    # -------------------
    # Variable Convergence Plot
    # -------------------
    st.subheader("Variable Convergence Over Iterations")
    fig2, ax2 = plt.subplots()
    steps_array = np.array(steps)
    for i in range(n):
        ax2.plot(range(1, len(steps)+1), steps_array[:, i], marker='o', label=f"x{i+1}")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Variable value")
    ax2.set_title("Jacobi Variable Convergence")
    ax2.legend()
    ax2.grid(True)
    st.pyplot(fig2)

    # -------------------
    # Heatmap of variable evolution
    # -------------------
    st.subheader("Heatmap of Variable Evolution")
    fig3, ax3 = plt.subplots()
    sns.heatmap(steps_array.T, annot=True, fmt=".4f", cmap="coolwarm", cbar=True, ax=ax3)
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("Variables")
    ax3.set_yticklabels([f"x{i+1}" for i in range(n)])
    st.pyplot(fig3)