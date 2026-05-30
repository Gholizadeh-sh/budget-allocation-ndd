import sys
import subprocess
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATASET_GENERATOR = str(BASE_DIR / "dataset_generator_unified.py")
OUT_DIR = str(PROJECT_DIR / "datasets_diffset_DC")

BASE_SEED = 20260523

RUNS = 3

CIPHERS = [
    "gift64",
    "present64",
    "rectangle64",
    "speck64",
]

ROUNDS_BY_CIPHER = {
    "gift64": [5],
    "present64": [5],
    "rectangle64": [5],
    "speck64": [5],
}

BUDGETS = [
    2**18,
]

KS = [1, 2, 3, 4, 7]

REPRESENTATIONS = [
    "shared_base",
]

MAIN_DELTAS = [
    "0x0",
    "0x4",
    "0x40",
    "0x400",
    "0x4000",
    "0x00000000F0000000",
    "0x0000F00000000000",
    "0x8000000000000001",
]

SINGLE_DELTA = "0x4"


KEY_BITS = {
    "gift64": 128,
    "present64": 80,
    "rectangle64": 80,
    "speck64": 128,
}


# ============================================================
# Helpers
# ============================================================


def make_key(cipher: str, seed: int) -> str:
    """
    Deterministically generate one key from seed.
    This gives reproducible experiments.
    """
    rng = random.Random(seed)
    key = rng.getrandbits(KEY_BITS[cipher])
    return hex(key)


def run_command(cmd):
    print("\n" + "=" * 80)
    print(" ".join(str(x) for x in cmd))
    print("=" * 80)

    subprocess.run(cmd, check=True)


def build_single(cipher, rounds, budget, run_id):
    seed = BASE_SEED + run_id
    key_seed = BASE_SEED * 1000 + run_id
    key = make_key(cipher, key_seed)

    tag = f"pilot_run{run_id}"

    cmd = [
        sys.executable,
        DATASET_GENERATOR,
        "--cipher",
        cipher,
        "--representation",
        "single",
        "--generation_type",
        "fixed_budget",
        "--rounds",
        str(rounds),
        "--budget",
        str(budget),
        "--delta",
        SINGLE_DELTA,
        "--seed",
        str(seed),
        "--key",
        key,
        "--out_dir",
        OUT_DIR,
        "--tag",
        tag,
    ]

    run_command(cmd)


def build_shared_base(cipher, rounds, budget, k, run_id):
    seed = BASE_SEED + run_id
    key_seed = BASE_SEED * 1000 + run_id
    key = make_key(cipher, key_seed)

    tag = f"pilot_run{run_id}"

    deltas = ",".join(MAIN_DELTAS)

    cmd = [
        sys.executable,
        DATASET_GENERATOR,
        "--cipher",
        cipher,
        "--representation",
        "shared_base",
        "--generation_type",
        "fixed_budget",
        "--rounds",
        str(rounds),
        "--budget",
        str(budget),
        "--k",
        str(k),
        "--deltas",
        deltas,
        "--seed",
        str(seed),
        "--key",
        key,
        "--out_dir",
        OUT_DIR,
        "--tag",
        tag,
    ]

    run_command(cmd)


def build_independent_pairs(cipher, rounds, budget, k, run_id):
    seed = BASE_SEED + run_id
    key_seed = BASE_SEED * 1000 + run_id
    key = make_key(cipher, key_seed)

    tag = f"pilot_run{run_id}"

    cmd = [
        sys.executable,
        DATASET_GENERATOR,
        "--cipher",
        cipher,
        "--representation",
        "independent_pairs",
        "--generation_type",
        "fixed_budget",
        "--rounds",
        str(rounds),
        "--budget",
        str(budget),
        "--k",
        str(k),
        "--delta",
        SINGLE_DELTA,
        "--seed",
        str(seed),
        "--key",
        key,
        "--out_dir",
        OUT_DIR,
        "--tag",
        tag,
    ]

    run_command(cmd)


# ============================================================
# Main launcher
# ============================================================


def main():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    for run_id in range(RUNS):
        for cipher in CIPHERS:
            for rounds in ROUNDS_BY_CIPHER[cipher]:
                for budget in BUDGETS:

                    # Build single only once per cipher/round/budget/run.
                    if "single" in REPRESENTATIONS:
                        build_single(cipher, rounds, budget, run_id)

                    for k in KS:
                        if k + 1 > len(MAIN_DELTAS):
                            print(f"skip shared_base k={k}: not enough deltas")
                            continue

                        if "shared_base" in REPRESENTATIONS:
                            build_shared_base(cipher, rounds, budget, k, run_id)

                        if "independent_pairs" in REPRESENTATIONS:
                            build_independent_pairs(cipher, rounds, budget, k, run_id)


if __name__ == "__main__":
    main()
