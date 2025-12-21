from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import math
import random
import os

class HashSimulator:
    def __init__(self, size):
        self.size = size
        self.table_size = int(size * 1.3) # 70-80% load factor to minimize collisions
        
        # Initialize Zobrist Table: 4 byte positions, 256 possible values per byte
        self.zobrist_table = [[random.getrandbits(64) for _ in range(256)] for _ in range(4)]

    # --- Hash Functions ---
    def hash_mod(self, key):
        return key % self.table_size

    def hash_mid_square(self, key):
        square = str(key * key)
        mid = len(square) // 2
        start = max(0, mid - 1)
        end = mid + 1
        res = int(square[start:end]) if len(square) > 2 else int(square)
        return res % self.table_size

    def hash_folding(self, key):
        s = str(key)
        parts = [int(s[i:i+2]) for i in range(0, len(s), 2)]
        return sum(parts) % self.table_size

    def hash_log8_square_sum(self, key):
        digits = [int(d) for d in str(abs(key)) if d != '0']
        if not digits: return 0
        log_sq_sum = sum((math.log(d, 8)**2) for d in digits)
        return int(log_sq_sum * 1000) % self.table_size

    def hash_zobrist(self, key):
        h = 0
        temp_key = int(key)
        for i in range(4):
            byte_val = temp_key & 0xFF
            h ^= self.zobrist_table[i][byte_val]
            temp_key >>= 8
        return h % self.table_size

    def hash_custom_mix(self, key):
        key = int(key)
        MASK64 = 0xFFFFFFFFFFFFFFFF
        x = key & MASK64
        x ^= (x >> 30) ^ (x >> 27)
        x = (x * 0x9E3779B185EBCA87) & MASK64
        x ^= (x >> 29) ^ (x >> 31)
        x = (x * 0xC2B2AE3D27D4EB4F) & MASK64
        x ^= x >> 32
        return x % self.table_size

    # --- Simulation ---
    def simulate_collisions(self, keys, hash_func, resolution_type):
        table = [None] * self.table_size
        collisions = 0
        
        for key in keys:
            h = hash_func(key)
            if table[h] is None:
                table[h] = key
            else:
                collisions += 1
                attempts = 0
                idx = h
                
                # Cap attempts to 2000 to prevent infinite loops/freezes on bad clustering
                while attempts < 2000:
                    attempts += 1
                    if resolution_type == "linear":
                        idx = (h + attempts) % self.table_size
                    elif resolution_type == "quadratic":
                        idx = (h + attempts**2) % self.table_size
                    elif resolution_type == "double":
                        h2 = 1 + (key % (self.table_size - 1))
                        idx = (h + attempts * h2) % self.table_size
                    elif resolution_type == "logarithmic":
                        i = attempts - 1
                        val = math.log2(2 + i)
                        step = max(1, int(val * val))
                        idx = (h + step) % self.table_size
                    
                    if table[idx] is None:
                        table[idx] = key
                        break
        
        return collisions, (collisions / len(keys)) * 100

def load_data_from_file(filename: str) -> np.ndarray:
    """Reads numbers from file; handles float-like strings (e.g., '6936.38') by casting to int."""
    if not os.path.exists(filename):
        print(f"Error: File '{filename}' not found. Returning empty array.")
        return np.array([], dtype=int)
    
    data = []
    with open(filename, 'r') as f:
        for line in f:
            clean_line = line.strip()
            if clean_line:
                try:
                    val = int(float(clean_line))
                    data.append(val)
                except ValueError:
                    print(f"Skipping invalid line in {filename}: {clean_line}")
    return np.array(data, dtype=int)

def run_experiment():
    input_sizes = [1000, 10000]
    
    file_map = {
        1000: {"Normal": "normal_1k.txt", "Uniform": "uniform_1k.txt", "Binomial": "binomial_1k.txt"},
        10000: {"Normal": "normal_10k.txt", "Uniform": "uniform_10k.txt", "Binomial": "binomial_10k.txt"}
    }
    
    resolutions = ["linear", "quadratic", "double", "logarithmic"]
    results = []

    print("Running simulations using uploaded files...")
    for size in input_sizes:
        sim = HashSimulator(size)
        
        hash_funcs = {
            "Mod": sim.hash_mod,
            "MidSq": sim.hash_mid_square,
            "Folding": sim.hash_folding,
            "Log8Sq": sim.hash_log8_square_sum,
            "CustomMix": sim.hash_custom_mix,
            "Zobrist": sim.hash_zobrist
        }

        distributions = {}
        current_files = file_map[size]
        
        for dist_name, filename in current_files.items():
            print(f"Loading {filename}...")
            data = load_data_from_file(filename)
            if len(data) > 0:
                distributions[dist_name] = data
            else:
                print(f"Skipping {dist_name} due to missing/empty file.")

        for dist_name, keys in distributions.items():
            for func_name, func in hash_funcs.items():
                for res in resolutions:
                    coll_count, coll_rate = sim.simulate_collisions(keys, func, res)
                    results.append({
                        "Size": size,
                        "Dist": dist_name,
                        "Func": func_name,
                        "Res": res,
                        "Collisions": coll_count,
                        "Collision%": coll_rate
                    })

    if not results:
        print("No results generated. Check if files exist.")
        return

    df = pd.DataFrame(results)
    df_display = df.copy()
    df_display['Collision%'] = df_display['Collision%'].map('{:.2f}%'.format)

    print("\n" + "="*50)
    print("FULL COLLISION DATA LOG")
    print("="*50)
    
    cols = ["Size", "Dist", "Func", "Res", "Collisions", "Collision%"]
    with pd.option_context('display.max_rows', None, 'display.width', 1000):
        print(df_display[cols])

    # --- Visualization ---
    for size in input_sizes:
        subset_size = df[df['Size'] == size]
        if subset_size.empty: continue
        
        fig, axes = plt.subplots(3, 1, figsize=(14, 18))
        fig.suptitle(f'Collision Analysis: Input Size {size}', fontsize=16, weight='bold')
        
        dist_types = ["Uniform", "Normal", "Binomial"]
        
        for idx, dist in enumerate(dist_types):
            ax = axes[idx]
            data = subset_size[subset_size['Dist'] == dist]
            
            if data.empty: 
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
                continue

            pivot_data = data.pivot(index='Func', columns='Res', values='Collision%')
            pivot_data.plot(kind='bar', ax=ax, width=0.8, edgecolor='black')
            
            ax.set_title(f'Data Distribution: {dist}', fontsize=12)
            ax.set_ylabel('Collision %')
            ax.set_xlabel('Hash Function')
            ax.legend(title='Resolution', bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(axis='y', linestyle='--', alpha=0.3)
            ax.set_ylim(0, 115) # Prevent label overlap with title
            
            for container in ax.containers:
                ax.bar_label(container, fmt='%.1f%%', padding=3, rotation=90, fontsize=8)

        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        plt.show()

if __name__ == "__main__":
    run_experiment()
