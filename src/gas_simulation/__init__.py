import math
import numpy as np
from random import uniform, random
import time

from gas_simulation.atom import Atom
from gas_simulation.simulation import Simulation
from gas_simulation.domain import Domain

atom_configs = [
    {
        "formula": "He",
        "radius": 1.1e-10,
        "mass": 6.646e-27,
        "count": 200,
        "speed": 789.45,
        "z_bounds": (-5e-9, -1.67e-9),
    },
    {
        "formula": "Ne",
        "radius": 1.54e-10,
        "mass": 3.351e-26,
        "count": 200,
        "speed": 351.57,
        "z_bounds": (-1.67e-9, 1.67e-9),
    },
    {
        "formula": "Ar",
        "radius": 1.88e-10,
        "mass": 6.634e-26,
        "count": 200,
        "speed": 249.88,
        "z_bounds": (1.67e-9, 5e-9),
    },
]

domain = Domain(10e-9, 10e-9, 10e-9)
atoms = []
finalT = 1.5e-10
deltaT = 1e-14

def init_atoms(use_height_domains=True):
    print("Initiating atoms randomly...")

    # Pre-allocate arrays for ultra-fast vectorized overlap checking
    total_atoms = sum(cfg["count"] for cfg in atom_configs)
    placed_positions = np.empty((total_atoms, 3), dtype=np.float64)
    placed_radii = np.empty(total_atoms, dtype=np.float64)
    placed_count = 0

    for cfg in atom_configs:
        r = cfg["radius"]
        mass = cfg["mass"]
        formula = cfg["formula"]
        speed = cfg["speed"]
        print("Initiating " + formula + " atoms.")

        # Keep atoms inside walls by padding bounds with the atom's radius
        x_min, x_max = -domain.lx / 2 + r, domain.lx / 2 - r
        y_min, y_max = -domain.ly / 2 + r, domain.ly / 2 - r

        if use_height_domains:
            z_min, z_max = cfg["z_bounds"][0] + r, cfg["z_bounds"][1] - r
        else:
            z_min, z_max = -domain.lz / 2 + r, domain.lz / 2 - r

        for _ in range(cfg["count"]):
            # Try placing the atom without overlapping existing ones
            for attempt in range(10000):
                pos = np.array([
                    uniform(x_min, x_max),
                    uniform(y_min, y_max),
                    uniform(z_min, z_max)
                ])

                if placed_count > 0:
                    # Vectorized distance squared check against all placed atoms
                    diffs = placed_positions[:placed_count] - pos
                    dist_sq = np.einsum("ij,ij->i", diffs, diffs)
                    min_dist = placed_radii[:placed_count] + r

                    if np.any(dist_sq < min_dist ** 2):
                        continue  # Overlap detected, retry

                # Valid position found
                placed_positions[placed_count] = pos
                placed_radii[placed_count] = r
                placed_count += 1
                break
            else:
                raise RuntimeError(f"Domain too crowded to place all {formula} atoms.")

            # Generate random 3D velocity vector on a sphere
            phi = random() * 2 * math.pi
            cos_theta = 2 * random() - 1
            sin_theta = math.sqrt(1 - cos_theta ** 2)

            vel = np.array([
                speed * sin_theta * math.cos(phi),
                speed * sin_theta * math.sin(phi),
                speed * cos_theta
            ])

            atoms.append(Atom(mass, r, formula, pos, vel))

def main():
    start = time.time()

    init_atoms(use_height_domains=True)

    sim = Simulation(atoms, domain)

    sim.open_export(filename="simulation", folder="export")

    t = 0
    total_steps = int(finalT / deltaT)
    for i in range(total_steps):
        sim.simulate(deltaT)
        t += deltaT
        if i % 50 == 0:
            sim.write_step_into_export(time=t)
        if i % 250 == 0:
            print(f"Simulated frame {i} / {total_steps}")

    sim.close_export()

    end = time.time() - start

    print("Export terminé avec succès dans le dossier 'export/' !")
    print(f"Took {end:.2f}s")
