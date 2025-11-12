import numpy as np
from numba import njit
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

@njit
def initialpositions(N, L, sigma):
    positions = np.empty((N, 2))
    i = 0
    while i < N:
        x, y = np.random.uniform(-L/2, L/2, 2)
        overlap = False
        for j in range(i):
            dx = x - positions[j, 0]
            dy = y - positions[j, 1]
            dx -= L * np.round(dx / L)
            dy -= L * np.round(dy / L)
            distancia = np.sqrt(dx**2 + dy**2)
            if distancia < sigma:
                overlap = True
                break
        if not overlap:
            positions[i, 0] = x
            positions[i, 1] = y
            i += 1
    return positions

@njit
def msd(pos0, pos_t):
    N = len(pos0)
    msdt = 0.0
    for i in range(N):
        msdt += (pos_t[i, 0] - pos0[i, 0])**2 + (pos_t[i, 1] - pos0[i, 1])**2
    return msdt / N

@njit(inline='always')
def pbc(x, y, L):
    x -= L * np.round(x / L)
    y -= L * np.round(y / L)
    return x, y
@njit
def montecarlo(delta, positions, sigma, L, N):
    positionsnopbc = np.copy(positions)
    positionspbc = np.copy(positions)
    for i in range(N):
        x_i, y_i = positions[i]
        etax, etay = np.random.uniform(0.0, 1.0, 2)
        novax = x_i + delta * (etax - 0.5)
        novay = y_i + delta * (etay - 0.5)
        xpbc, ypbc = pbc(novax, novay, L)
        overlap = False
        for j in range(N):
            if j != i:
                dx = novax - positionspbc[j, 0]
                dy = novay - positionspbc[j, 1]
                dx, dy = pbc(dx, dy, L)
                dist = np.sqrt(dx**2 + dy**2)
                if dist < sigma:
                    overlap = True
                    break
        if not overlap:
            positionsnopbc[i, 0] = novax
            positionsnopbc[i, 1] = novay
            positionspbc[i, 0] = xpbc
            positionspbc[i, 1] = ypbc
    return positionsnopbc, positionspbc

@njit
def initialconf_hardwalls(phi, sigma, N, Lx, Ly):
    positions = np.empty((N, 2))
    i = 0
    while i < N:
        x, y = np.random.uniform(-Lx/2 + sigma, Lx/2 - sigma), np.random.uniform(-Ly/2 + sigma, Ly/2 - sigma)
        overlap = False
        for j in range(i):
            dx = x - positions[j, 0]
            dy = y - positions[j, 1]
            dist = np.sqrt(dx**2 + dy**2)
            if dist < sigma:
                overlap = True
                break
        if not overlap:
            positions[i, 0] = x
            positions[i, 1] = y
            i += 1
    return positions

@njit
def triangular_lattice_positions(phi, sigma, N, Lx, Ly):
    realLx = Lx - sigma
    realLy = Ly - sigma
    area_per_particle = np.pi * sigma**2 / (4 * phi)
    Nx = int(np.sqrt(N * realLx / realLy)) + 1
    Ny = int(np.ceil(N / Nx)) + 1
    
    ax = realLx / max(Nx - 1, 1)
    ay = realLy / max(Ny - 1, 1)

    positions = np.empty((N, 2))
    x_offset = -Lx / 2 + sigma / 2
    y_offset = -Ly / 2 + sigma / 2
    n = 0
    
    for i in range(Nx):
        for j in range(Ny):
            if n >= N:
                break
            x = x_offset + i * ax
            y = y_offset + j * ay + (i % 2) * (ay / 2)
            positions[n, 0] = x
            positions[n, 1] = y
            n += 1
        if n >= N:
            break
    
    return positions

@njit
def montecarlo_hardwalls(delta, positions, sigma, Lx, Ly, N):
    positions_new = positions.copy()
    xmin = -Lx/2 + sigma/2.0
    xmax = Lx/2 - sigma/2.0
    ymin = -Ly/2 + sigma/2.0
    ymax = Ly/2 - sigma/2.0

    for i in range(N):
        xi = positions[i, 0]
        yi = positions[i, 1]
        
        etax = np.random.rand()
        etay = np.random.rand()
        x_new = xi + delta * (etax - 0.5)
        y_new = yi + delta * (etay - 0.5)
        
        if x_new < xmin or x_new > xmax or y_new < ymin or y_new > ymax:
            continue
        overlap = False
        for j in range(N):
            if j == i:
                continue
            dx = x_new - positions[j, 0]
            dy = y_new - positions[j, 1]
            if dx*dx + dy*dy < sigma*sigma:
                overlap = True
                break
        if not overlap:
            positions_new[i, 0] = x_new
            positions_new[i, 1] = y_new

    return positions_new, positions_new

@njit
def montecarlo_gravity(delta, positions, sigma, Lx, Ly, N, m, g, beta):
    positions_new = positions.copy()
    n_attempts = 0
    n_accepted = 0

    xmin = -Lx/2.0 + 0.5 * sigma
    xmax =  Lx/2.0 - 0.5 * sigma
    ymin = -Ly/2.0 + 0.5 * sigma
    ymax =  Ly/2.0 - 0.5 * sigma

    for i in range(N):
        xi, yi = positions[i]
        x_new = xi + delta * (np.random.rand() - 0.5)
        y_new = yi + delta * (np.random.rand() - 0.5)
        n_attempts += 1
        if (x_new < xmin) or (x_new > xmax) or (y_new < ymin) or (y_new > ymax):
            continue
        overlap = False
        for j in range(N):
            if j == i:
                continue
            dx = x_new - positions[j, 0]
            dy = y_new - positions[j, 1]
            if dx*dx + dy*dy < (sigma * sigma):
                overlap = True
                break
        if overlap:
            continue

        deltaE = m * g * (y_new - yi)
        accept = (deltaE <= 0.0) or (np.random.rand() < np.exp(-beta * deltaE))
        if accept:
            positions_new[i, 0] = x_new
            positions_new[i, 1] = y_new
            n_accepted += 1

    return positions_new, n_accepted, n_attempts

"""
1.1 msd for different delta/sigma
"""
phi = 0.05
sigma = 1.0
N = 1000
L = np.sqrt((np.pi * sigma**2 * N) / (4 * phi))
deltas = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
passosMC = 10**4  # numerro de MC steps

pos0 = initialpositions(N, L, sigma)
MSD_dades = {}

for delta in deltas:
    posicions = np.copy(pos0)
    msd_valors = np.zeros(passosMC)
    for t in range(passosMC):
        posicionsnopbc, posicionspbc = montecarlo(delta, posicions, sigma, L, N)
        msd_valors[t] = msd(pos0, posicionsnopbc)
        posicions = np.copy(posicionsnopbc)
    MSD_dades[delta] = msd_valors


plt.figure(figsize=(7, 6))
colors = plt.cm.YlGnBu(np.linspace(0, 1, len(deltas)))
for i, delta in enumerate(deltas):
    plt.scatter(np.arange(passosMC), MSD_dades[delta], color=colors[i], label=f'$\delta/\sigma$={delta}')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('MC steps', fontsize=11)
plt.ylabel('MSD', fontsize=11)
plt.legend()
plt.tight_layout()
plt.show()

"""
1.2 msd fit to find D
"""
D_values = []
deltas = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
for delta in deltas:
    msd_vals = MSD_dades[delta]
    time = np.arange(passosMC)
    start = passosMC // 2
    slope, _ = np.polyfit(time[start:], msd_vals[start:], 1)
    D = slope / 4.0
    D_values.append(D)

coeffs_power = np.polyfit(np.log(deltas), np.log(D_values), 1)
alpha, log_k = coeffs_power
k = np.exp(log_k)
D_power=k*deltas**alpha
print(f"Power-law fit: D(δ) = {k:.3e}·δ^{alpha:.2f}")

D_analytical = deltas**2 / 24.0

plt.figure(figsize=(7, 6))
plt.plot(deltas, D_values, 'o-', color='teal', lw=2, label='Simulation')
plt.plot(deltas, D_power, 'r--', lw=2,
         label=fr'Power-law fit: $D(\delta) = 3.18\times10^{{-2}}\cdot\delta^{{{alpha:.2f}}}$')
plt.xscale('log')
plt.yscale('log')
plt.xlabel(r'$\delta$', fontsize=11)
plt.ylabel(r'Diffusivity $D$', fontsize=11)
plt.legend()
plt.grid(True, which='both', ls='--', alpha=0.4)
plt.tick_params(axis='both', which='major', direction='in', length=6, width=1.2, labelsize=11)
plt.tick_params(axis='both', which='minor', direction='in', length=3, width=1.0)
plt.tight_layout()
plt.show()

"""
2.1 msd for different phis. eq time
"""
phis = np.array([0.05, 0.2, 0.5])
sigma = 1.0
N = 1000
delta = 0.1
MCsteps = 10**4
snapshot_steps = [0, 10, 100]

MSD_data = {}
snapshots = {}

for phi in phis:
    L = np.sqrt(np.pi * sigma**2 * N / (4 * phi))
    Lx = Ly = L
    positions0 = triangular_lattice_positions(phi, sigma, N, Lx, Ly)
    positions = positions0.copy()
    MSD_values = np.zeros(MCsteps)
    snapdict = {0: positions0.copy()}
    next_snap_idx = 1

    for t in range(1, MCsteps + 1):
        posnopbc, pospbc = montecarlo(delta, positions, sigma, L, N)
        MSD_values[t - 1] = msd(positions0, posnopbc)
        positions = posnopbc
        if next_snap_idx < len(snapshot_steps) and t == snapshot_steps[next_snap_idx]:
            snapdict[t] = pospbc.copy()
            next_snap_idx += 1

    MSD_data[phi] = MSD_values
    snapshots[phi] = snapdict

colors = plt.cm.YlGnBu(np.linspace(0.2, 1, len(phis)))
fig, ax = plt.subplots(figsize=(7, 6))
for i, phi in enumerate(phis):
    ax.plot(np.arange(1, MCsteps + 1), MSD_data[phi], color=colors[i], lw=2, label=f"$\\phi={phi}$")
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel("MC steps")
ax.set_ylabel("MSD")
ax.legend()
plt.tick_params(axis='both', which='major', direction='in', length=6, width=1.2, labelsize=11)
plt.tick_params(axis='both', which='minor', direction='in', length=3, width=1.0)
plt.tight_layout()
plt.show()

"""
2.2 configuration starting from triangular lattice and relaxation towards eq
"""
L=100
N = 1000
phi_values = [0.05, 0.2, 0.5]
delta = 0.1/sigma
passosMC = 10**4
snapshot_steps = [0, 1000, 5000, 10000]
colors=['#472d7b', '#2c728e', '#7ad151']

for i, phi in enumerate(phi_values):
    sigma = 2*L*np.sqrt(phi/(np.pi*N))
    pos0, L = triangular_lattice_positions(phi, sigma, N)
    pos = np.copy(pos0)
    msd_vals = np.zeros(passosMC)
    for t in range(passosMC):
        posnopbc, pospbc = montecarlo(delta, pos, sigma, L, N)
        msd_vals[t] = msd(pos0, posnopbc)
        pos = posnopbc
        if t in snapshot_steps:
            plt.figure(figsize=(6, 6))
            plt.scatter(pos[:, 0], pos[:, 1], s=10, color=colors[i])
            plt.gca().set_aspect('equal')
            plt.xlim(-(L+2)/2, (L+2)/2)
            plt.ylim(-(L+2)/2, (L+2)/2)
            plt.xlabel('x')
            plt.ylabel('y')
            plt.tight_layout()
            plt.tick_params(axis='both', which='major', direction='in', length=6, width=1.2, labelsize=11)
            plt.tick_params(axis='both', which='minor', direction='in', length=3, width=1.0)
            plt.show()
    equil_step = np.where(msd_vals >= 0.5 * msd_vals[-1])[0][0]

"""
5. jean perrin experiment. sedimentation with gravity
"""
N = 100
m = 1.0
T = 1.0
beta = 1.0
sigma = 1.0
phi_target = 0.5
phi = phi_target
area_disk = np.pi * (sigma/2)**2
Lx = np.sqrt(N * area_disk / (phi_target * 10))
Ly = 10 * Lx


delta = 0.1
MCsteps = 10**4
snapshot_steps = {0, 10**2, 10**4}
gravities = np.array([0, 0.01, 0.1, 1, 10])
snapshots = {}

for g in gravities:
    positions = initialconf_hardwalls(phi, sigma, N, Lx, Ly)
    snapdict = {}
    for step in range(1, MCsteps + 1):
        positions, n_acc, n_att = montecarlo_gravity(delta, positions, sigma, Lx, Ly, N, m, g, beta)
        if step in snapshot_steps:
            snapdict[step] = positions.copy()
    snapshots[g] = snapdict

fig, axes = plt.subplots(1, len(gravities), figsize=(len(gravities), 5), constrained_layout=True)
colors = plt.cm.viridis(np.linspace(0, 1, 3))
color = colors[0]

for ax, g in zip(axes, gravities):
    ax.set_aspect('equal')
    ax.set_xlim(-Lx / 2, Lx / 2)
    ax.set_ylim(-Ly / 2, Ly / 2)

    positions = snapshots[g][10**3]  
    for x, y in positions:
        circle = plt.Circle((x, y), sigma / 2)
        ax.add_patch(circle)

    ax.set_title(f'g = {g}', fontsize=14)
    ax.set_xticks([])
    ax.set_yticks([])

plt.show()